#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <ctype.h>
#include <inttypes.h>
#include "freertos/FreeRTOS.h"
#include "freertos/task.h"
#include "freertos/semphr.h"
#include "esp_log.h"
#include "esp_err.h"
#include "esp_timer.h"
#include "esp_heap_caps.h"
#include "esp_event.h"
#include "esp_netif.h"
#include "esp_wifi.h"
#include "esp_http_server.h"
#include "esp_http_client.h"
#include "esp_crt_bundle.h"
#include "esp_mac.h"
#include "nvs.h"
#include "nvs_flash.h"
#include "cJSON.h"
#include "driver/i2c_master.h"
#include "font5x9.h"

#define AP_SSID                 "Pocket-AI"
#define AP_PASSWORD             "pocketai"
#define AP_CHANNEL              6
#define AP_MAX_CLIENTS           8
#define MODEL_NAME              "openai/gpt-oss-120b"
#define GROQ_URL                "https://api.groq.com/openai/v1/chat/completions"
#define MAX_COMPLETION_TOKENS   65536
#define HTTP_RESPONSE_CAP       (1024u * 1024u)
#define MAX_ANSWER_BYTES        (512u * 1024u)
#define MAX_PROMPT_BYTES        4096
#define DISPLAY_COLS            21
#define ROW_TEXT_BYTES          (DISPLAY_COLS + 1)
#define MAX_ROWS                262144u
#define TRANSCRIPT_RESERVE      (4u * 1024u * 1024u)
#define CHAT_TURNS              8
#define HISTORY_USER_BYTES      512
#define HISTORY_ASSIST_BYTES    2048
#define OLED_W                  128
#define OLED_H                  64
#define OLED_SDA                8
#define OLED_SCL                9
#define OLED_ADDR               0x3c
#define OLED_LINES              6

static const char *TAG = "pocket_ai";
static const char SYSTEM_PROMPT[] =
    "You are Pocket AI, a helpful general-purpose assistant. Answer the user's question directly and accurately. "
    "Use plain ASCII characters only. Keep answers concise unless the user asks for detail. Do not invent facts. "
    "Use paragraphs and simple lists when useful. Avoid markdown tables because the answer is shown on a small OLED.";

/* Each row has an implicit stable serial number equal to its array index. */
typedef struct __attribute__((packed)) {
    char text[ROW_TEXT_BYTES];
    uint8_t role;
} transcript_row_t;
typedef struct {
    char user[HISTORY_USER_BYTES];
    char assistant[HISTORY_ASSIST_BYTES];
} chat_turn_t;
typedef struct {
    char *bytes;
    size_t len;
    size_t cap;
    size_t limit;
    bool oom;
} byte_buffer_t;

static transcript_row_t *g_rows;
static uint32_t g_row_count;
static uint32_t g_row_capacity;
static uint32_t g_latest_you_row;
static uint32_t g_view_row;
static bool g_has_question;
static bool g_overflow;
static bool g_thinking;
static bool g_sta_connected;
static uint8_t g_ap_clients;
static bool g_server_started;
static bool g_wifi_started;
static bool g_chat_worker_active;
static bool g_chat_pending;
static bool g_clear_in_progress;
static bool g_last_chat_ok;
static int64_t g_thinking_started_us;
static uint32_t g_chat_id;
static uint32_t g_last_chat_id;
static char g_last_chat_message[192] = "Ready";
static char g_wifi_ssid[33];
static char g_wifi_password[65];
static char g_api_key[128];
static char g_status[48] = "Starting";
static chat_turn_t g_history[CHAT_TURNS];
static uint8_t g_history_count;
static SemaphoreHandle_t g_lock;
static httpd_handle_t g_httpd;
static esp_netif_t *g_ap_netif;
static esp_netif_t *g_sta_netif;
static esp_timer_handle_t g_reconnect_timer;
static i2c_master_bus_handle_t g_i2c_bus;
static i2c_master_dev_handle_t g_oled;
static bool g_oled_ok;
static uint8_t g_framebuffer[OLED_W * OLED_H / 8];

static void secure_zero(void *memory, size_t length)
{
    volatile uint8_t *p = (volatile uint8_t *)memory;
    while (length--) *p++ = 0;
}

static void sensitive_free(char *text)
{
    if (!text) return;
    secure_zero(text, strlen(text) + 1);
    free(text);
}

static void set_status(const char *s)
{
    if (g_lock) xSemaphoreTake(g_lock, portMAX_DELAY);
    snprintf(g_status, sizeof(g_status), "%s", s ? s : "Ready");
    if (g_lock) xSemaphoreGive(g_lock);
}

static void transcript_allocate(void)
{
    size_t free_psram = heap_caps_get_free_size(MALLOC_CAP_SPIRAM | MALLOC_CAP_8BIT);
    size_t usable = free_psram > TRANSCRIPT_RESERVE ? free_psram - TRANSCRIPT_RESERVE : 0;
    size_t requested = usable / sizeof(transcript_row_t);
    if (requested > MAX_ROWS) requested = MAX_ROWS;
    uint32_t rows = (uint32_t)requested;
    while (rows >= 1024) {
        g_rows = heap_caps_calloc(rows, sizeof(transcript_row_t), MALLOC_CAP_SPIRAM | MALLOC_CAP_8BIT);
        if (g_rows) break;
        rows = rows > 5120 ? rows - 4096 : 1024;
    }
    if (g_rows) g_row_capacity = rows;
    ESP_LOGI(TAG, "Transcript rows: %" PRIu32 " (%.2f MiB PSRAM)", g_row_capacity,
             ((double)g_row_capacity * sizeof(transcript_row_t)) / (1024.0 * 1024.0));
}

static uint32_t row_add_locked(const char *text, uint8_t role)
{
    if (!g_rows || g_row_count >= g_row_capacity ||
        (role != 3 && g_row_count >= g_row_capacity - 2)) {
        g_overflow = true;
        return UINT32_MAX;
    }
    uint32_t id = g_row_count++;
    snprintf(g_rows[id].text, sizeof(g_rows[id].text), "%s", text ? text : "");
    g_rows[id].role = role;
    return id;
}

/* Wrap only at word boundaries; stable array indices are the displayed row serials. */
static void append_word_locked(uint32_t *current, size_t *used, const char *word, size_t wn, uint8_t role)
{
    if (!wn) return;
    if (*current == UINT32_MAX) {
        *current = row_add_locked("", role);
        *used = 0;
        if (*current == UINT32_MAX) return;
    }
    if (*used && *used + 1 + wn <= DISPLAY_COLS) {
        g_rows[*current].text[(*used)++] = ' ';
        g_rows[*current].text[*used] = 0;
    } else if (*used) {
        *current = row_add_locked("", role);
        *used = 0;
        if (*current == UINT32_MAX) return;
    }
    for (size_t i = 0; i < wn; ++i) {
        if (*used >= DISPLAY_COLS) {
            *current = row_add_locked("", role);
            *used = 0;
            if (*current == UINT32_MAX) return;
        }
        g_rows[*current].text[(*used)++] = word[i];
        g_rows[*current].text[*used] = 0;
    }
}

typedef struct {
    uint32_t current;
    size_t used;
    char word[512];
    size_t word_len;
} transcript_append_state_t;

static void append_text_chunk_locked(const char *text, uint8_t role, bool prefix, bool final,
                                     transcript_append_state_t *state)
{
    if (!text || !g_rows || !state) return;
    if (prefix) {
        state->current = row_add_locked(role == 1 ? "YOU:" : "AI:", role);
        if (state->current == UINT32_MAX) return;
        state->used = strlen(g_rows[state->current].text);
        state->word_len = 0;
    }
    const unsigned char *p = (const unsigned char *)text;
    while (*p) {
        unsigned char c = *p++;
        if (c == '\r') continue;
        if (c == '\n') {
            if (state->word_len)
                append_word_locked(&state->current, &state->used, state->word, state->word_len, role);
            state->word_len = 0;
            if (state->current == UINT32_MAX && g_overflow) return;
            state->current = row_add_locked("", role);
            state->used = 0;
            if (state->current == UINT32_MAX) return;
            continue;
        }
        if (c < 32 || c > 126) c = ' ';
        if (isspace(c)) {
            if (state->word_len)
                append_word_locked(&state->current, &state->used, state->word, state->word_len, role);
            state->word_len = 0;
            if (state->current == UINT32_MAX && g_overflow) return;
        } else {
            if (state->word_len + 1 >= sizeof(state->word)) {
                append_word_locked(&state->current, &state->used, state->word, state->word_len, role);
                state->word_len = 0;
                if (state->current == UINT32_MAX && g_overflow) return;
            }
            state->word[state->word_len++] = (char)c;
        }
    }
    if (final && state->word_len) {
        append_word_locked(&state->current, &state->used, state->word, state->word_len, role);
        state->word_len = 0;
    }
}

static void append_text_locked(const char *text, uint8_t role, bool prefix)
{
    transcript_append_state_t state = { .current = UINT32_MAX };
    append_text_chunk_locked(text, role, prefix, true, &state);
}

static bool transcript_append_answer_chunks(uint32_t chat_id, const char *answer)
{
    const char *text = answer && *answer ? answer : "(empty reply)";
    size_t length = strlen(text);
    size_t offset = 0;
    bool first = true;
    transcript_append_state_t state = { .current = UINT32_MAX };
    do {
        char chunk[1025];
        size_t part = length - offset;
        if (part > sizeof(chunk) - 1) part = sizeof(chunk) - 1;
        memcpy(chunk, text + offset, part);
        chunk[part] = 0;
        bool final = offset + part == length;

        xSemaphoreTake(g_lock, portMAX_DELAY);
        if (chat_id != g_chat_id || !g_chat_pending || g_clear_in_progress) {
            xSemaphoreGive(g_lock);
            return false;
        }
        if (first && g_row_capacity - g_row_count < 4) {
            g_overflow = true;
            xSemaphoreGive(g_lock);
            return true;
        }
        append_text_chunk_locked(chunk, 2, first, final, &state);
        bool overflow = g_overflow;
        xSemaphoreGive(g_lock);
        if (overflow) return true;
        first = false;
        offset += part;
        if (offset < length) taskYIELD();
    } while (first || offset < length);
    return true;
}

static bool transcript_begin_question(uint32_t chat_id, const char *question)
{
    xSemaphoreTake(g_lock, portMAX_DELAY);
    if (g_clear_in_progress || chat_id != g_chat_id) {
        xSemaphoreGive(g_lock);
        return false;
    }
    uint32_t prior_gap = g_has_question ? 2u : 0u;
    if (g_overflow || g_row_count + prior_gap + 5u >= g_row_capacity) {
        g_overflow = true;
        row_add_locked("Transcript full.", 3);
        row_add_locked("Start a new chat.", 3);
        g_view_row = g_row_count > OLED_LINES ? g_row_count - OLED_LINES : 0;
        snprintf(g_status, sizeof(g_status), "Start a new chat");
        xSemaphoreGive(g_lock);
        return false;
    }
    for (uint32_t i = 0; i < prior_gap; ++i) {
        if (row_add_locked("", 1) == UINT32_MAX) {
            row_add_locked("Transcript full.", 3);
            row_add_locked("Start a new chat.", 3);
            g_view_row = g_row_count > OLED_LINES ? g_row_count - OLED_LINES : 0;
            snprintf(g_status, sizeof(g_status), "Start a new chat");
            xSemaphoreGive(g_lock);
            return false;
        }
    }
    uint32_t before = g_row_count;
    append_text_locked(question, 1, true);
    if (g_overflow) {
        row_add_locked("Transcript full.", 3);
        row_add_locked("Start a new chat.", 3);
        g_view_row = before;
        g_thinking = false;
        snprintf(g_status, sizeof(g_status), "Start a new chat");
        xSemaphoreGive(g_lock);
        return false;
    }
    g_latest_you_row = before;
    g_has_question = true;
    g_view_row = g_latest_you_row;
    if (row_add_locked("", 1) == UINT32_MAX) {
        row_add_locked("Transcript full.", 3);
        row_add_locked("Start a new chat.", 3);
        g_view_row = g_latest_you_row;
        g_thinking = false;
        snprintf(g_status, sizeof(g_status), "Start a new chat");
        xSemaphoreGive(g_lock);
        return false;
    }
    g_thinking = true;
    g_thinking_started_us = esp_timer_get_time();
    snprintf(g_status, sizeof(g_status), "Thinking");
    xSemaphoreGive(g_lock);
    return true;
}

static void history_add_locked(const char *user, const char *assistant)
{
    if (g_history_count == CHAT_TURNS) {
        memmove(g_history, g_history + 1, sizeof(g_history[0]) * (CHAT_TURNS - 1));
        g_history_count--;
    }
    chat_turn_t *t = &g_history[g_history_count++];
    snprintf(t->user, sizeof(t->user), "%s", user ? user : "");
    if (assistant) {
        size_t n = strlen(assistant);
        const char *start = n > sizeof(t->assistant) - 1 ? assistant + n - (sizeof(t->assistant) - 1) : assistant;
        snprintf(t->assistant, sizeof(t->assistant), "%s", start);
    } else t->assistant[0] = 0;
}

static void transcript_finish_chat(uint32_t chat_id, const char *prompt,
                                   const char *answer, const char *error, bool ok)
{
    if (ok && !transcript_append_answer_chunks(chat_id, answer)) return;

    xSemaphoreTake(g_lock, portMAX_DELAY);
    if (chat_id == g_chat_id && g_chat_pending) {
        if (ok) {
            if (g_overflow) {
                uint32_t notice = g_row_count;
                row_add_locked("Transcript full.", 3);
                row_add_locked("Start a new chat.", 3);
                g_view_row = notice;
            } else {
                g_view_row = g_latest_you_row;
            }
            if (!g_overflow) history_add_locked(prompt, answer);
            snprintf(g_last_chat_message, sizeof(g_last_chat_message),
                     "%s", g_overflow ? "Transcript full. Start a new chat." : "Reply shown on OLED.");
        } else {
            char display_error[240];
            snprintf(display_error, sizeof(display_error), "Request failed: %.190s", error ? error : "Unknown error");
            append_text_locked(display_error, 3, true);
            g_view_row = g_latest_you_row;
            snprintf(g_last_chat_message, sizeof(g_last_chat_message), "%.191s", display_error);
        }
        g_chat_pending = false;
        g_thinking = false;
        g_last_chat_id = chat_id;
        g_last_chat_ok = ok;
        snprintf(g_status, sizeof(g_status), "%s", ok ? (g_overflow ? "Start a new chat" : "Ready") : "Request failed");
    }
    xSemaphoreGive(g_lock);
}

static void transcript_clear(void)
{
    xSemaphoreTake(g_lock, portMAX_DELAY);
    if (g_clear_in_progress) {
        xSemaphoreGive(g_lock);
        return;
    }
    g_clear_in_progress = true;
    ++g_chat_id;
    if (!g_chat_id) ++g_chat_id;
    g_row_count = 0;
    g_latest_you_row = 0;
    g_view_row = 0;
    g_has_question = false;
    g_overflow = false;
    g_thinking = false;
    g_chat_pending = false;
    g_history_count = 0;
    secure_zero(g_history, sizeof(g_history));
    g_last_chat_id = 0;
    g_last_chat_ok = false;
    secure_zero(g_last_chat_message, sizeof(g_last_chat_message));
    snprintf(g_last_chat_message, sizeof(g_last_chat_message), "New chat ready.");
    snprintf(g_status, sizeof(g_status), "Clearing chat");
    xSemaphoreGive(g_lock);

    bool worker_active = true;
    for (unsigned i = 0; i < 100; ++i) {
        xSemaphoreTake(g_lock, portMAX_DELAY);
        worker_active = g_chat_worker_active;
        xSemaphoreGive(g_lock);
        if (!worker_active) break;
        vTaskDelay(pdMS_TO_TICKS(10));
    }
    if (worker_active)
        ESP_LOGW(TAG, "Chat cache clear waited for the worker; stale replies remain invalidated");
    if (g_rows) secure_zero(g_rows, (size_t)g_row_capacity * sizeof(*g_rows));

    xSemaphoreTake(g_lock, portMAX_DELAY);
    g_row_count = 0;
    g_latest_you_row = 0;
    g_view_row = 0;
    g_has_question = false;
    g_overflow = false;
    row_add_locked("New chat ready.", 3);
    snprintf(g_status, sizeof(g_status), "Ready");
    g_clear_in_progress = false;
    xSemaphoreGive(g_lock);
    ESP_LOGI(TAG, "New chat cleared transcript and conversation cache; Wi-Fi and API settings kept");
}

/* Small 5x9 glyph renderer; OLED rows use the same exact indices as the transcript. */
static void oled_pixel(int x, int y, bool on)
{
    if (x < 0 || x >= OLED_W || y < 0 || y >= OLED_H) return;
    size_t idx = (size_t)x + (size_t)(y / 8) * OLED_W;
    uint8_t bit = 1u << (y & 7);
    if (on) g_framebuffer[idx] |= bit; else g_framebuffer[idx] &= (uint8_t)~bit;
}
static void oled_text(int x, int y, const char *s)
{
    if (!s) return;
    while (*s && x < OLED_W - 5) {
        unsigned char c = (unsigned char)*s++;
        if (c < 32 || c > 126) c = ' ';
        const uint16_t *glyph = g_font5x9[c - 32];
        for (int col = 0; col < 5; ++col)
            for (int row = 0; row < 9; ++row)
                oled_pixel(x + col, y + row, (glyph[col] >> row) & 1);
        x += 6;
    }
}
static esp_err_t oled_send(const uint8_t *data, size_t n)
{
    return i2c_master_transmit(g_oled, data, n, 100);
}
static void oled_flush(void)
{
    if (!g_oled_ok) return;
    uint8_t packet[OLED_W + 1];
    for (uint8_t page = 0; page < 8; ++page) {
        packet[0] = 0x40;
        memcpy(packet + 1, g_framebuffer + page * OLED_W, OLED_W);
        if (oled_send(packet, sizeof(packet)) != ESP_OK) { g_oled_ok = false; break; }
    }
}
static void oled_init(void)
{
    i2c_master_bus_config_t bus = {
        .i2c_port = I2C_NUM_0, .sda_io_num = OLED_SDA, .scl_io_num = OLED_SCL,
        .clk_source = I2C_CLK_SRC_DEFAULT, .glitch_ignore_cnt = 7,
        .flags.enable_internal_pullup = true
    };
    if (i2c_new_master_bus(&bus, &g_i2c_bus) != ESP_OK) return;
    i2c_device_config_t dev = {
        .dev_addr_length = I2C_ADDR_BIT_LEN_7, .device_address = OLED_ADDR,
        .scl_speed_hz = 400000, .flags.disable_ack_check = false
    };
    if (i2c_master_bus_add_device(g_i2c_bus, &dev, &g_oled) != ESP_OK) return;
    const uint8_t init[] = {0x00,0xae,0xd5,0x80,0xa8,0x3f,0xd3,0x00,0x40,0x8d,0x14,0x20,0x00,
                            0xa1,0xc8,0xda,0x12,0x81,0x7f,0xd9,0xf1,0xdb,0x40,0xa4,0xa6,0xaf};
    if (oled_send(init, sizeof(init)) == ESP_OK) g_oled_ok = true;
}

static void draw_typing_indicator(uint32_t elapsed_ms)
{
    static const int centers[] = {50, 64, 78};
    static const uint8_t pulse[] = {1, 1, 2, 3, 3, 2, 1, 1};
    uint32_t frame = (elapsed_ms / 120u) % 8u;
    memset(g_framebuffer, 0, sizeof(g_framebuffer));
    for (size_t i = 0; i < sizeof(centers) / sizeof(centers[0]); ++i) {
        int radius = pulse[(frame + (uint32_t)i * 2u) % 8u];
        for (int dy = -radius; dy <= radius; ++dy) {
            for (int dx = -radius; dx <= radius; ++dx) {
                if (dx * dx + dy * dy <= radius * radius)
                    oled_pixel(centers[i] + dx, 27 + dy, true);
            }
        }
    }
    oled_text(28, 43, "AI is typing");
}
static void oled_task(void *arg)
{
    (void)arg;
    oled_init();
    ESP_LOGI(TAG, "OLED %s at I2C address 0x%02x (SDA=%d SCL=%d)",
             g_oled_ok ? "ready" : "not detected", OLED_ADDR, OLED_SDA, OLED_SCL);
    while (true) {
        bool thinking, has_question;
        int64_t thinking_started;
        uint32_t view, count;
        uint8_t ap_clients;
        char status[sizeof(g_status)];
        char lines[OLED_LINES][ROW_TEXT_BYTES];
        xSemaphoreTake(g_lock, portMAX_DELAY);
        thinking = g_thinking; has_question = g_has_question;
        thinking_started = g_thinking_started_us;
        view = g_view_row; count = g_row_count;
        ap_clients = g_ap_clients;
        snprintf(status, sizeof(status), "%s", g_status);
        memset(lines, 0, sizeof(lines));
        for (uint32_t i = 0; i < OLED_LINES; ++i) {
            uint32_t row = view + i;
            if (row < count) memcpy(lines[i], g_rows[row].text, ROW_TEXT_BYTES);
        }
        xSemaphoreGive(g_lock);

        if (thinking && esp_timer_get_time() - thinking_started >= 850000) {
            uint32_t elapsed_ms = (uint32_t)((esp_timer_get_time() - thinking_started) / 1000);
            draw_typing_indicator(elapsed_ms);
        } else if (has_question || count) {
            memset(g_framebuffer, 0, sizeof(g_framebuffer));
            for (int i = 0; i < OLED_LINES; ++i) oled_text(1, i * 10, lines[i]);
        } else {
            memset(g_framebuffer, 0, sizeof(g_framebuffer));
            oled_text(1, 1, "WiFi: Pocket-AI");
            oled_text(1, 11, "Pass: pocketai");
            oled_text(1, 21, "Host:");
            oled_text(1, 31, "http://192.168.4.1");
            oled_text(1, 41, status);
            oled_text(1, 51, ap_clients ? "Device: Connected" : "Device: Not connected");
        }
        oled_flush();
        vTaskDelay(pdMS_TO_TICKS(55));
    }
}

static void *cjson_alloc(size_t size)
{
    void *p = heap_caps_malloc(size, MALLOC_CAP_SPIRAM | MALLOC_CAP_8BIT);
    return p ? p : malloc(size);
}
static void cjson_free(void *p) { heap_caps_free(p); }
static void cjson_psram_init(void)
{
    cJSON_Hooks hooks = { .malloc_fn = cjson_alloc, .free_fn = cjson_free };
    cJSON_InitHooks(&hooks);
}
static void cjson_scrub_tree(cJSON *item)
{
    if (!item) return;
    for (cJSON *child = item->child; child; child = child->next) cjson_scrub_tree(child);
    if (item->valuestring) secure_zero(item->valuestring, strlen(item->valuestring) + 1);
    if (item->string) secure_zero(item->string, strlen(item->string) + 1);
}

static void cjson_secure_delete(cJSON *item)
{
    if (!item) return;
    cjson_scrub_tree(item);
    cJSON_Delete(item);
}

static bool read_request_body(httpd_req_t *req, char **out, size_t max_len)
{
    *out = NULL;
    if (req->content_len <= 0 || (size_t)req->content_len > max_len) return false;
    size_t n = (size_t)req->content_len;
    char *buf = heap_caps_malloc(n + 1, MALLOC_CAP_SPIRAM | MALLOC_CAP_8BIT);
    if (!buf) buf = malloc(n + 1);
    if (!buf) return false;
    size_t received = 0;
    while (received < n) {
        int r = httpd_req_recv(req, buf + received, n - received);
        if (r <= 0) { free(buf); return false; }
        received += (size_t)r;
    }
    buf[n] = 0;
    *out = buf;
    return true;
}
static esp_err_t send_response(httpd_req_t *req, const char *status, const char *type, const char *body)
{
    httpd_resp_set_status(req, status);
    httpd_resp_set_type(req, type);
    return httpd_resp_sendstr(req, body ? body : "");
}
static esp_err_t index_handler(httpd_req_t *req)
{
    extern const unsigned char pocket_ai_html_start[] asm("_binary_pocket_ai_html_start");
    extern const unsigned char pocket_ai_html_end[] asm("_binary_pocket_ai_html_end");
    httpd_resp_set_type(req, "text/html; charset=utf-8");
    httpd_resp_set_hdr(req, "Cache-Control", "no-store, no-cache, must-revalidate");
    return httpd_resp_send(req, (const char *)pocket_ai_html_start,
                           pocket_ai_html_end - pocket_ai_html_start);
}
static void reconnect_timer_cb(void *arg)
{
    (void)arg;
    if (g_wifi_started && g_wifi_ssid[0]) esp_wifi_connect();
}
static void wifi_event_handler(void *arg, esp_event_base_t base, int32_t id, void *data)
{
    (void)arg;
    (void)data;
    if (base == WIFI_EVENT && id == WIFI_EVENT_AP_STACONNECTED) {
        xSemaphoreTake(g_lock, portMAX_DELAY);
        if (g_ap_clients < UINT8_MAX) ++g_ap_clients;
        uint8_t clients = g_ap_clients;
        xSemaphoreGive(g_lock);
        ESP_LOGI(TAG, "Pocket-AI has %u connected device(s)", (unsigned)clients);
    } else if (base == WIFI_EVENT && id == WIFI_EVENT_AP_STADISCONNECTED) {
        xSemaphoreTake(g_lock, portMAX_DELAY);
        if (g_ap_clients > 0) --g_ap_clients;
        uint8_t clients = g_ap_clients;
        xSemaphoreGive(g_lock);
        ESP_LOGI(TAG, "Pocket-AI has %u connected device(s)", (unsigned)clients);
    } else if (base == WIFI_EVENT && id == WIFI_EVENT_STA_DISCONNECTED) {
        xSemaphoreTake(g_lock, portMAX_DELAY);
        g_sta_connected = false;
        bool has_ssid = g_wifi_ssid[0] != 0;
        xSemaphoreGive(g_lock);
        set_status(has_ssid ? "Wi-Fi reconnecting" : "Set up Wi-Fi");
        if (has_ssid && g_reconnect_timer) {
            esp_timer_stop(g_reconnect_timer);
            esp_timer_start_once(g_reconnect_timer, 2500000);
        }
    } else if (base == WIFI_EVENT && id == WIFI_EVENT_STA_CONNECTED) {
        set_status("Wi-Fi connected");
    } else if (base == IP_EVENT && id == IP_EVENT_STA_GOT_IP) {
        xSemaphoreTake(g_lock, portMAX_DELAY);
        g_sta_connected = true;
        xSemaphoreGive(g_lock);
        set_status("Internet connected");
        ESP_LOGI(TAG, "Station received an IP address");
    }
}
static void wifi_start(void)
{
    ESP_ERROR_CHECK(esp_netif_init());
    ESP_ERROR_CHECK(esp_event_loop_create_default());
    g_ap_netif = esp_netif_create_default_wifi_ap();
    g_sta_netif = esp_netif_create_default_wifi_sta();
    wifi_init_config_t cfg = WIFI_INIT_CONFIG_DEFAULT();
    ESP_ERROR_CHECK(esp_wifi_init(&cfg));
    ESP_ERROR_CHECK(esp_wifi_set_storage(WIFI_STORAGE_FLASH));
    ESP_ERROR_CHECK(esp_event_handler_register(WIFI_EVENT, ESP_EVENT_ANY_ID, wifi_event_handler, NULL));
    ESP_ERROR_CHECK(esp_event_handler_register(IP_EVENT, IP_EVENT_STA_GOT_IP, wifi_event_handler, NULL));
    const esp_timer_create_args_t timer_args = { .callback = reconnect_timer_cb, .name = "wifi_reconnect" };
    ESP_ERROR_CHECK(esp_timer_create(&timer_args, &g_reconnect_timer));

    wifi_config_t ap = {0};
    memcpy(ap.ap.ssid, AP_SSID, sizeof(AP_SSID));
    memcpy(ap.ap.password, AP_PASSWORD, sizeof(AP_PASSWORD));
    ap.ap.ssid_len = strlen(AP_SSID);
    ap.ap.channel = AP_CHANNEL;
    ap.ap.max_connection = AP_MAX_CLIENTS;
    ap.ap.authmode = WIFI_AUTH_WPA2_PSK;
    ESP_ERROR_CHECK(esp_wifi_set_mode(WIFI_MODE_APSTA));
    ESP_ERROR_CHECK(esp_wifi_set_config(WIFI_IF_AP, &ap));
    if (g_wifi_ssid[0]) {
        wifi_config_t sta = {0};
        memcpy(sta.sta.ssid, g_wifi_ssid, strnlen(g_wifi_ssid, sizeof(sta.sta.ssid)));
        memcpy(sta.sta.password, g_wifi_password, strnlen(g_wifi_password, sizeof(sta.sta.password)));
        sta.sta.scan_method = WIFI_ALL_CHANNEL_SCAN;
        sta.sta.failure_retry_cnt = 2;
        ESP_ERROR_CHECK(esp_wifi_set_config(WIFI_IF_STA, &sta));
    }
    ESP_ERROR_CHECK(esp_wifi_start());
    g_wifi_started = true;
    if (g_wifi_ssid[0]) ESP_ERROR_CHECK(esp_wifi_connect());
    ESP_LOGI(TAG, "Access point Pocket-AI started; setup host is http://192.168.4.1");
}
static void wifi_reconfigure(void)
{
    if (!g_wifi_started || !g_wifi_ssid[0]) return;
    esp_wifi_disconnect();
    wifi_config_t sta = {0};
    memcpy(sta.sta.ssid, g_wifi_ssid, strnlen(g_wifi_ssid, sizeof(sta.sta.ssid)));
    memcpy(sta.sta.password, g_wifi_password, strnlen(g_wifi_password, sizeof(sta.sta.password)));
    sta.sta.scan_method = WIFI_ALL_CHANNEL_SCAN;
    sta.sta.failure_retry_cnt = 2;
    esp_wifi_set_config(WIFI_IF_STA, &sta);
    esp_wifi_connect();
}
static void load_saved_settings(void)
{
    nvs_handle_t nvs;
    esp_err_t e = nvs_open("pocket_ai", NVS_READONLY, &nvs);
    if (e != ESP_OK) { ESP_LOGI(TAG, "No saved Wi-Fi/API settings yet"); return; }
    size_t n = sizeof(g_wifi_ssid); nvs_get_str(nvs, "wifi_ssid", g_wifi_ssid, &n);
    n = sizeof(g_wifi_password); nvs_get_str(nvs, "wifi_pass", g_wifi_password, &n);
    n = sizeof(g_api_key); nvs_get_str(nvs, "or_key", g_api_key, &n);
    nvs_close(nvs);
    ESP_LOGI(TAG, "Saved settings loaded; credentials are not printed");
}
static void copy_json_string(cJSON *root, const char *key, char *dst, size_t cap)
{
    cJSON *item = cJSON_GetObjectItemCaseSensitive(root, key);
    if (cJSON_IsString(item) && item->valuestring) snprintf(dst, cap, "%s", item->valuestring);
    else if (cap) dst[0] = 0;
}
static esp_err_t setup_get_handler(httpd_req_t *req)
{
    bool wifi_saved, key_saved, connected;
    xSemaphoreTake(g_lock, portMAX_DELAY);
    wifi_saved = g_wifi_ssid[0] != 0; key_saved = g_api_key[0] != 0; connected = g_sta_connected;
    xSemaphoreGive(g_lock);
    char json[160];
    snprintf(json, sizeof(json), "{\"wifi_saved\":%s,\"key_saved\":%s,\"connected\":%s}",
             wifi_saved ? "true" : "false", key_saved ? "true" : "false",
             connected ? "true" : "false");
    return send_response(req, "200 OK", "application/json", json);
}
static esp_err_t setup_post_handler(httpd_req_t *req)
{
    char *body = NULL;
    if (!read_request_body(req, &body, 1024))
        return send_response(req, "400 Bad Request", "text/plain", "Invalid setup request.");
    cJSON *root = cJSON_Parse(body);
    sensitive_free(body);
    if (!cJSON_IsObject(root)) {
        cjson_secure_delete(root);
        return send_response(req, "400 Bad Request", "text/plain", "Invalid setup details.");
    }
    char ssid[33], pass[65], key[128];
    copy_json_string(root, "ssid", ssid, sizeof(ssid));
    copy_json_string(root, "wifi_password", pass, sizeof(pass));
    copy_json_string(root, "api_key", key, sizeof(key));
    cjson_secure_delete(root);
    if (!ssid[0] && !g_wifi_ssid[0])
        return send_response(req, "400 Bad Request", "text/plain", "Enter the internet Wi-Fi name.");
    if (key[0] && strncmp(key, "gsk_", 4) != 0)
        return send_response(req, "400 Bad Request", "text/plain", "Groq keys begin with gsk_.");
    if (!key[0] && !g_api_key[0])
        return send_response(req, "400 Bad Request", "text/plain", "Enter a Groq API key in Setup.");

    nvs_handle_t nvs;
    esp_err_t e = nvs_open("pocket_ai", NVS_READWRITE, &nvs);
    if (e == ESP_OK) {
        if (ssid[0]) e = nvs_set_str(nvs, "wifi_ssid", ssid);
        if (e == ESP_OK && pass[0]) e = nvs_set_str(nvs, "wifi_pass", pass);
        if (e == ESP_OK && key[0]) e = nvs_set_str(nvs, "or_key", key);
        if (e == ESP_OK) e = nvs_commit(nvs);
        nvs_close(nvs);
    }
    if (e != ESP_OK) {
        ESP_LOGE(TAG, "Could not save settings to NVS: %s", esp_err_to_name(e));
        return send_response(req, "500 Internal Server Error", "text/plain", "Could not save settings on the board.");
    }
    xSemaphoreTake(g_lock, portMAX_DELAY);
    if (ssid[0]) snprintf(g_wifi_ssid, sizeof(g_wifi_ssid), "%s", ssid);
    if (pass[0]) snprintf(g_wifi_password, sizeof(g_wifi_password), "%s", pass);
    if (key[0]) snprintf(g_api_key, sizeof(g_api_key), "%s", key);
    xSemaphoreGive(g_lock);
    bool wifi_changed = ssid[0] || pass[0];
    if (wifi_changed) {
        wifi_reconfigure();
        set_status("Settings saved; connecting");
        ESP_LOGI(TAG, "Wi-Fi settings saved; reconnecting without printing credentials");
    } else {
        set_status(g_sta_connected ? "Internet connected" : "Settings saved");
        ESP_LOGI(TAG, "API settings saved; Wi-Fi session kept open");
    }
    return send_response(req, "200 OK", "text/plain", "Saved on ESP32. Connecting to internet Wi-Fi.");
}
static void buffer_release(byte_buffer_t *b)
{
    if (b->bytes) {
        secure_zero(b->bytes, b->cap);
        heap_caps_free(b->bytes);
    }
    memset(b, 0, sizeof(*b));
}
static esp_err_t api_http_event(esp_http_client_event_t *evt)
{
    if (evt->event_id != HTTP_EVENT_ON_DATA || evt->data_len <= 0) return ESP_OK;
    byte_buffer_t *b = (byte_buffer_t *)evt->user_data;
    size_t need = b->len + (size_t)evt->data_len + 1;
    if (need > b->limit) { b->oom = true; return ESP_FAIL; }
    if (need > b->cap) {
        size_t nc = b->cap ? b->cap : 65536;
        while (nc < need && nc < b->limit) nc *= 2;
        if (nc > b->limit) nc = b->limit;
        char *next = heap_caps_malloc(nc, MALLOC_CAP_SPIRAM | MALLOC_CAP_8BIT);
        if (!next) { b->oom = true; return ESP_FAIL; }
        if (b->bytes) {
            memcpy(next, b->bytes, b->len);
            secure_zero(b->bytes, b->cap);
            heap_caps_free(b->bytes);
        }
        b->bytes = next; b->cap = nc;
    }
    memcpy(b->bytes + b->len, evt->data, evt->data_len);
    b->len += (size_t)evt->data_len;
    b->bytes[b->len] = 0;
    return ESP_OK;
}
static void sanitize_ascii(const char *src, char *dst, size_t cap)
{
    size_t n = 0; bool space = false;
    if (!src || !cap) return;
    while (*src && n + 1 < cap) {
        unsigned char c = (unsigned char)*src++;
        if (c == '\r') continue;
        if (c == '\n') {
            while (n && dst[n - 1] == ' ') --n;
            dst[n++] = '\n'; space = false;
        } else if (c == '\t' || c < 32 || c > 126) {
            if (!space && n && dst[n - 1] != '\n') { dst[n++] = ' '; space = true; }
        } else { dst[n++] = (char)c; space = false; }
    }
    while (n && (dst[n - 1] == ' ' || dst[n - 1] == '\n')) --n;
    dst[n] = 0;
}
static bool chat_request_cancelled(uint32_t chat_id)
{
    if (!chat_id) return false;
    xSemaphoreTake(g_lock, portMAX_DELAY);
    bool cancelled = chat_id != g_chat_id || !g_chat_pending || g_clear_in_progress;
    xSemaphoreGive(g_lock);
    return cancelled;
}

static void chat_history_release(chat_turn_t *history)
{
    if (!history) return;
    secure_zero(history, sizeof(g_history));
    heap_caps_free(history);
}

static bool groq_request(const char *prompt, bool verify_only, uint32_t chat_id,
                         char *answer, size_t answer_cap, char *error, size_t error_cap)
{
    char key[sizeof(g_api_key)] = {0};
    char auth[160] = {0};
    chat_turn_t *history = heap_caps_malloc(sizeof(g_history), MALLOC_CAP_SPIRAM | MALLOC_CAP_8BIT);
    if (!history) {
        snprintf(error, error_cap, "Not enough memory to prepare chat history.");
        return false;
    }
    uint8_t history_count;
    bool connected;
    xSemaphoreTake(g_lock, portMAX_DELAY);
    snprintf(key, sizeof(key), "%s", g_api_key);
    connected = g_sta_connected;
    history_count = g_history_count;
    memcpy(history, g_history, sizeof(g_history));
    xSemaphoreGive(g_lock);
    if (!connected) {
        snprintf(error, error_cap, "No internet Wi-Fi yet. Check settings.");
        chat_history_release(history);
        secure_zero(key, sizeof(key));
        return false;
    }
    if (!key[0]) {
        snprintf(error, error_cap, "Add a Groq API key in Setup.");
        chat_history_release(history);
        secure_zero(key, sizeof(key));
        return false;
    }

    cJSON *root = cJSON_CreateObject();
    cJSON *messages = cJSON_CreateArray();
    if (!root || !messages) {
        cjson_secure_delete(root); cjson_secure_delete(messages);
        snprintf(error, error_cap, "Not enough memory to prepare the AI request.");
        chat_history_release(history);
        secure_zero(key, sizeof(key));
        return false;
    }
    cJSON_AddStringToObject(root, "model", MODEL_NAME);
    cJSON_AddNumberToObject(root, "max_completion_tokens", verify_only ? 8 : MAX_COMPLETION_TOKENS);
    cJSON_AddNumberToObject(root, "temperature", 0.35);
    cJSON_AddItemToObject(root, "messages", messages);
    cJSON *system = cJSON_CreateObject();
    cJSON_AddStringToObject(system, "role", "system");
    cJSON_AddStringToObject(system, "content", SYSTEM_PROMPT);
    cJSON_AddItemToArray(messages, system);
    if (!verify_only) {
        for (uint8_t i = 0; i < history_count; ++i) {
            cJSON *u = cJSON_CreateObject();
            cJSON_AddStringToObject(u, "role", "user");
            cJSON_AddStringToObject(u, "content", history[i].user);
            cJSON_AddItemToArray(messages, u);
            if (history[i].assistant[0]) {
                cJSON *a = cJSON_CreateObject();
                cJSON_AddStringToObject(a, "role", "assistant");
                cJSON_AddStringToObject(a, "content", history[i].assistant);
                cJSON_AddItemToArray(messages, a);
            }
        }
    }
    cJSON *user = cJSON_CreateObject();
    cJSON_AddStringToObject(user, "role", "user");
    cJSON_AddStringToObject(user, "content", prompt);
    cJSON_AddItemToArray(messages, user);
    char *request_body = cJSON_PrintUnformatted(root);
    cjson_secure_delete(root);
    if (!request_body) {
        snprintf(error, error_cap, "Not enough memory to prepare the AI request.");
        chat_history_release(history);
        secure_zero(key, sizeof(key));
        return false;
    }

    byte_buffer_t response = { .limit = HTTP_RESPONSE_CAP };
    esp_http_client_config_t config = {
        .url = GROQ_URL,
        .method = HTTP_METHOD_POST,
        .event_handler = api_http_event,
        .user_data = &response,
        .timeout_ms = 60000,
        .buffer_size = 4096,
        .buffer_size_tx = 4096,
        .keep_alive_enable = true,
        .is_async = true,
        .crt_bundle_attach = esp_crt_bundle_attach,
    };
    esp_http_client_handle_t client = esp_http_client_init(&config);
    bool ok = false;
    if (!client) {
        snprintf(error, error_cap, "Could not start the secure Groq connection.");
        goto done;
    }
    snprintf(auth, sizeof(auth), "Bearer %s", key);
    esp_http_client_set_header(client, "Authorization", auth);
    esp_http_client_set_header(client, "Content-Type", "application/json");
    esp_http_client_set_header(client, "Accept", "application/json");
    esp_http_client_set_post_field(client, request_body, strlen(request_body));
    esp_err_t result = ESP_OK;
    bool cancelled = false;
    for (;;) {
        if (chat_request_cancelled(chat_id)) {
            cancelled = true;
            break;
        }
        result = esp_http_client_perform(client);
        if (result != ESP_ERR_HTTP_EAGAIN) break;
        if (chat_request_cancelled(chat_id)) {
            cancelled = true;
            break;
        }
        vTaskDelay(pdMS_TO_TICKS(20));
    }
    if (cancelled) {
        snprintf(error, error_cap, "Request cancelled by New Chat.");
        esp_http_client_cleanup(client);
        goto done;
    }
    int code = esp_http_client_get_status_code(client);
    if (result != ESP_OK || response.oom) {
        snprintf(error, error_cap, "%s", response.oom
                 ? "The answer exceeded the device memory limit."
                 : "Could not reach Groq. Check Wi-Fi and try again.");
        esp_http_client_cleanup(client);
        goto done;
    }
    if (code < 200 || code >= 300) {
        const char *message = NULL;
        cJSON *err_root = response.bytes ? cJSON_Parse(response.bytes) : NULL;
        cJSON *err = cJSON_GetObjectItemCaseSensitive(err_root, "error");
        cJSON *msg = cJSON_GetObjectItemCaseSensitive(err, "message");
        if (cJSON_IsString(msg)) message = msg->valuestring;
        if (message && *message) sanitize_ascii(message, error, error_cap);
        else snprintf(error, error_cap, "Groq request failed (HTTP %d).", code);
        cjson_secure_delete(err_root);
        esp_http_client_cleanup(client);
        goto done;
    }
    if (verify_only) {
        ok = true;
        esp_http_client_cleanup(client);
        goto done;
    }

    cJSON *json = response.bytes ? cJSON_Parse(response.bytes) : NULL;
    cJSON *choices = cJSON_GetObjectItemCaseSensitive(json, "choices");
    cJSON *first = cJSON_IsArray(choices) ? cJSON_GetArrayItem(choices, 0) : NULL;
    cJSON *message = cJSON_GetObjectItemCaseSensitive(first, "message");
    cJSON *content = cJSON_GetObjectItemCaseSensitive(message, "content");
    if (!cJSON_IsString(content) || !content->valuestring) {
        snprintf(error, error_cap, "Groq returned no answer text.");
        cjson_secure_delete(json);
        esp_http_client_cleanup(client);
        goto done;
    }
    size_t source_len = strlen(content->valuestring);
    sanitize_ascii(content->valuestring, answer, answer_cap);
    if (source_len >= answer_cap - 32) {
        size_t used = strlen(answer);
        if (used + 23 < answer_cap) snprintf(answer + used, answer_cap - used, "\n[Answer reached device limit]");
    }
    cjson_secure_delete(json);
    esp_http_client_cleanup(client);
    ok = true;

done:
    if (response.bytes) buffer_release(&response);
    if (request_body) {
        secure_zero(request_body, strlen(request_body) + 1);
        cJSON_free(request_body);
    }
    secure_zero(auth, sizeof(auth));
    secure_zero(key, sizeof(key));
    chat_history_release(history);
    return ok;
}

typedef struct {
    uint32_t id;
    char prompt[MAX_PROMPT_BYTES + 1];
} chat_job_t;

static void chat_worker_task(void *arg)
{
    chat_job_t *job = (chat_job_t *)arg;
    uint32_t chat_id = job->id;
    char *prompt = job->prompt;
    char *answer = heap_caps_malloc(MAX_ANSWER_BYTES, MALLOC_CAP_SPIRAM | MALLOC_CAP_8BIT);
    if (!answer) answer = malloc(MAX_ANSWER_BYTES);
    char error[192] = {0};
    bool ok = false;
    if (answer) {
        answer[0] = 0;
        ok = groq_request(prompt, false, chat_id, answer, MAX_ANSWER_BYTES, error, sizeof(error));
    } else {
        snprintf(error, sizeof(error), "Not enough memory to receive an answer.");
    }

    transcript_finish_chat(chat_id, prompt, answer ? answer : "", error, ok);
    xSemaphoreTake(g_lock, portMAX_DELAY);
    bool completed = g_chat_id == chat_id && g_last_chat_id == chat_id;
    xSemaphoreGive(g_lock);
    if (!ok && completed) ESP_LOGW(TAG, "AI request failed: %s", error);
    else if (completed) ESP_LOGI(TAG, "AI reply received and stored in transcript");
    else ESP_LOGI(TAG, "Discarded stale chat reply after New Chat");
    if (answer) {
        secure_zero(answer, MAX_ANSWER_BYTES);
        free(answer);
    }
    secure_zero(job, sizeof(*job));
    free(job);
    xSemaphoreTake(g_lock, portMAX_DELAY);
    g_chat_worker_active = false;
    xSemaphoreGive(g_lock);
    vTaskDelete(NULL);
}

static esp_err_t chat_handler(httpd_req_t *req)
{
    char *body = NULL;
    if (!read_request_body(req, &body, MAX_PROMPT_BYTES))
        return send_response(req, "400 Bad Request", "text/plain", "Message is empty or too long.");
    while (*body && isspace((unsigned char)body[strlen(body) - 1]))
        body[strlen(body) - 1] = 0;
    char *prompt = body;
    while (*prompt && isspace((unsigned char)*prompt)) ++prompt;
    if (!*prompt) {
        sensitive_free(body);
        return send_response(req, "400 Bad Request", "text/plain", "Type a message first.");
    }
    bool verify = strcmp(prompt, "Reply only OK.") == 0;
    if (verify) {
        char answer[32] = {0};
        char error[192] = {0};
        bool ok = groq_request(prompt, true, 0, answer, sizeof(answer), error, sizeof(error));
        sensitive_free(body);
        if (!ok) {
            ESP_LOGW(TAG, "Groq connection check failed: %s", error);
            return send_response(req, "502 Bad Gateway", "text/plain", error);
        }
        ESP_LOGI(TAG, "Groq connection check succeeded");
        return send_response(req, "200 OK", "text/plain", "Connected");
    }

    chat_job_t *job = heap_caps_calloc(1, sizeof(*job), MALLOC_CAP_SPIRAM | MALLOC_CAP_8BIT);
    if (!job) job = calloc(1, sizeof(*job));
    if (!job) {
        sensitive_free(body);
        return send_response(req, "503 Service Unavailable", "text/plain", "Not enough memory to start this reply.");
    }
    snprintf(job->prompt, sizeof(job->prompt), "%s", prompt);

    xSemaphoreTake(g_lock, portMAX_DELAY);
    bool worker_busy = g_chat_worker_active;
    bool clearing = g_clear_in_progress;
    bool full = g_overflow || g_row_count + 8 >= g_row_capacity;
    if (!worker_busy && !clearing && !full) {
        ++g_chat_id;
        if (!g_chat_id) ++g_chat_id;
        job->id = g_chat_id;
        g_chat_worker_active = true;
    }
    xSemaphoreGive(g_lock);
    if (worker_busy || clearing) {
        secure_zero(job, sizeof(*job));
        free(job);
        sensitive_free(body);
        return send_response(req, "409 Conflict", "text/plain", "A reply is still finishing. Please wait, or start a new chat.");
    }
    if (full) {
        xSemaphoreTake(g_lock, portMAX_DELAY);
        g_overflow = true;
        row_add_locked("Transcript full.", 3);
        row_add_locked("Start a new chat.", 3);
        g_view_row = g_row_count > OLED_LINES ? g_row_count - OLED_LINES : 0;
        snprintf(g_status, sizeof(g_status), "Start a new chat");
        xSemaphoreGive(g_lock);
        secure_zero(job, sizeof(*job));
        free(job);
        sensitive_free(body);
        return send_response(req, "409 Conflict", "text/plain", "Transcript row limit reached. Start a new chat.");
    }
    if (!transcript_begin_question(job->id, prompt)) {
        xSemaphoreTake(g_lock, portMAX_DELAY);
        bool cleared = job->id != g_chat_id || g_clear_in_progress;
        if (job->id == g_chat_id) g_chat_worker_active = false;
        xSemaphoreGive(g_lock);
        secure_zero(job, sizeof(*job));
        free(job);
        sensitive_free(body);
        return send_response(req, "409 Conflict", "text/plain",
                             cleared ? "A reply is still finishing. Please wait, or start a new chat."
                                     : "Transcript row limit reached. Start a new chat.");
    }
    xSemaphoreTake(g_lock, portMAX_DELAY);
    g_chat_pending = true;
    snprintf(g_last_chat_message, sizeof(g_last_chat_message), "Thinking");
    xSemaphoreGive(g_lock);

    uint32_t submitted_id = job->id;
    BaseType_t task_result = xTaskCreate(chat_worker_task, "ai_reply", 24 * 1024, job, 4, NULL);
    sensitive_free(body);
    if (task_result != pdPASS) {
        transcript_finish_chat(job->id, job->prompt, "", "Could not start the AI worker task.", false);
        secure_zero(job, sizeof(*job));
        free(job);
        xSemaphoreTake(g_lock, portMAX_DELAY);
        g_chat_worker_active = false;
        xSemaphoreGive(g_lock);
        return send_response(req, "503 Service Unavailable", "text/plain", "Could not start the AI request. Try again.");
    }
    char id_header[16];
    snprintf(id_header, sizeof(id_header), "%" PRIu32, submitted_id);
    httpd_resp_set_status(req, "202 Accepted");
    httpd_resp_set_type(req, "text/plain");
    httpd_resp_set_hdr(req, "X-Chat-Id", id_header);
    return httpd_resp_sendstr(req, "Thinking");
}

static esp_err_t chat_status_handler(httpd_req_t *req)
{
    char query[32] = {0}, id_text[16] = {0};
    uint32_t requested = 0;
    if (httpd_req_get_url_query_str(req, query, sizeof(query)) == ESP_OK &&
        httpd_query_key_value(query, "id", id_text, sizeof(id_text)) == ESP_OK)
        requested = (uint32_t)strtoul(id_text, NULL, 10);
    char state[16] = "cancelled";
    char message[sizeof(g_last_chat_message)] = "Chat was cleared.";
    xSemaphoreTake(g_lock, portMAX_DELAY);
    if (requested && requested != g_chat_id) {
        snprintf(state, sizeof(state), "cancelled");
    } else if (requested && requested == g_chat_id && g_chat_pending) {
        snprintf(state, sizeof(state), "running");
        snprintf(message, sizeof(message), "Thinking");
    } else if (requested && requested == g_chat_id && requested == g_last_chat_id) {
        snprintf(state, sizeof(state), "%s", g_last_chat_ok ? "complete" : "failed");
        snprintf(message, sizeof(message), "%s", g_last_chat_message);
    }
    xSemaphoreGive(g_lock);
    httpd_resp_set_type(req, "text/plain; charset=utf-8");
    httpd_resp_set_hdr(req, "Cache-Control", "no-store");
    httpd_resp_set_hdr(req, "X-Chat-State", state);
    return httpd_resp_sendstr(req, message);
}

static esp_err_t scroll_handler(httpd_req_t *req)
{
    char *body = NULL;
    if (!read_request_body(req, &body, 16))
        return send_response(req, "400 Bad Request", "text/plain", "Invalid display command.");
    if (strncmp(body, "CLEAR", 5) == 0) {
        transcript_clear();
    } else {
        xSemaphoreTake(g_lock, portMAX_DELAY);
        if (strncmp(body, "UP", 2) == 0) {
            if (g_view_row > 0) --g_view_row;
        } else if (strncmp(body, "DOWN", 4) == 0) {
            uint32_t max_start = g_row_count > OLED_LINES ? g_row_count - OLED_LINES : 0;
            if (g_view_row < max_start) ++g_view_row;
        } else if (strncmp(body, "HOME", 4) == 0) {
            g_view_row = g_has_question ? g_latest_you_row : 0;
        } else {
            xSemaphoreGive(g_lock);
            sensitive_free(body);
            return send_response(req, "400 Bad Request", "text/plain", "Unknown display command.");
        }
        xSemaphoreGive(g_lock);
    }
    sensitive_free(body);
    return send_response(req, "200 OK", "text/plain", "OLED updated.");
}

static esp_err_t server_start(void)
{
    httpd_config_t cfg = HTTPD_DEFAULT_CONFIG();
    cfg.server_port = 80;
    cfg.max_open_sockets = 7;
    cfg.max_uri_handlers = 8;
    cfg.stack_size = 24576;
    cfg.recv_wait_timeout = 30;
    cfg.send_wait_timeout = 15;
    cfg.lru_purge_enable = true;
    esp_err_t e = httpd_start(&g_httpd, &cfg);
    if (e != ESP_OK) return e;
    httpd_uri_t routes[] = {
        { .uri = "/", .method = HTTP_GET, .handler = index_handler },
        { .uri = "/api/setup", .method = HTTP_GET, .handler = setup_get_handler },
        { .uri = "/api/setup", .method = HTTP_POST, .handler = setup_post_handler },
        { .uri = "/api/chat", .method = HTTP_POST, .handler = chat_handler },
        { .uri = "/api/chat/status", .method = HTTP_GET, .handler = chat_status_handler },
        { .uri = "/api/scroll", .method = HTTP_POST, .handler = scroll_handler },
    };
    for (size_t i = 0; i < sizeof(routes) / sizeof(routes[0]); ++i) {
        e = httpd_register_uri_handler(g_httpd, &routes[i]);
        if (e != ESP_OK) { httpd_stop(g_httpd); g_httpd = NULL; return e; }
    }
    g_server_started = true;
    ESP_LOGI(TAG, "Web app ready at http://192.168.4.1/");
    return ESP_OK;
}

void app_main(void)
{
    g_lock = xSemaphoreCreateMutex();
    if (!g_lock) {
        ESP_LOGE(TAG, "Could not create state lock");
        return;
    }
    cjson_psram_init();
    esp_err_t nvs_err = nvs_flash_init();
    if (nvs_err != ESP_OK) {
        /* Never erase NVS automatically: Wi-Fi and API settings must survive app updates. */
        ESP_LOGE(TAG, "NVS init failed (%s); kept stored data intact", esp_err_to_name(nvs_err));
    } else {
        load_saved_settings();
    }
    transcript_allocate();
    if (!g_rows) {
        g_row_capacity = 1024;
        g_rows = heap_caps_calloc(g_row_capacity, sizeof(transcript_row_t),
                                  MALLOC_CAP_INTERNAL | MALLOC_CAP_8BIT);
        ESP_LOGW(TAG, "Using small internal-memory transcript fallback");
    }
    g_row_count = 0;
    g_latest_you_row = 0;
    g_view_row = 0;
    g_has_question = false;
    g_overflow = false;
    g_thinking = false;
    g_history_count = 0;
    secure_zero(g_history, sizeof(g_history));
    if (g_rows) secure_zero(g_rows, (size_t)g_row_capacity * sizeof(*g_rows));
    ESP_LOGI(TAG, "Volatile conversation cache cleared at boot; saved Wi-Fi and API settings retained");
    wifi_start();
    esp_err_t web_err = server_start();
    if (web_err != ESP_OK) ESP_LOGE(TAG, "Web server start failed: %s", esp_err_to_name(web_err));
    BaseType_t task_ok = xTaskCreate(oled_task, "oled_ui", 6144, NULL, 5, NULL);
    if (task_ok != pdPASS) ESP_LOGE(TAG, "Could not start OLED task");
    ESP_LOGI(TAG, "Ready; transcript capacity is %" PRIu32 " indexed rows", g_row_capacity);
}

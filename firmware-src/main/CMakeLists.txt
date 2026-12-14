configure_file("${CMAKE_CURRENT_LIST_DIR}/../../phone-ui/index.html"
               "${CMAKE_CURRENT_BINARY_DIR}/pocket_ai.html" COPYONLY)
idf_component_register(SRCS "main.c" INCLUDE_DIRS "."
                       REQUIRES esp_driver_i2c esp_http_server esp_http_client esp_wifi
                                esp_event esp_netif nvs_flash cjson mbedtls esp_timer)
target_add_binary_data(${COMPONENT_LIB}
                       "${CMAKE_CURRENT_BINARY_DIR}/pocket_ai.html"
                       TEXT RENAME_TO "pocket_ai_html")

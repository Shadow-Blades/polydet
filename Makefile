CC      := gcc
CFLAGS  := -std=c11 -D_POSIX_C_SOURCE=200809L -Wall -Wextra -Werror -O2 -fPIC -fvisibility=hidden -pthread -Iinclude
LDFLAGS := -shared -pthread -lrt

ASAN_CFLAGS  := -std=c11 -D_POSIX_C_SOURCE=200809L -Wall -Wextra -Werror -O1 -g -fno-omit-frame-pointer -fsanitize=address,undefined -pthread -Iinclude
ASAN_LDFLAGS := -fsanitize=address,undefined -pthread -lrt

BUILD_DIR       := build
HDRS            := src/polydet_internal.h include/polydet.h include/polydet_crc.h include/polydet_notify.h
SRCS            := src/arena.c src/ring.c src/replay.c src/crc_fast.c src/notify.c
OBJS            := $(BUILD_DIR)/arena.o $(BUILD_DIR)/ring.o $(BUILD_DIR)/replay.o $(BUILD_DIR)/crc_fast.o $(BUILD_DIR)/notify.o
LIB             := $(BUILD_DIR)/libpolydet.so
TEST_BIN        := $(BUILD_DIR)/test_c_core
ASAN_BIN        := $(BUILD_DIR)/test_c_core_asan
TEST_CRC_BIN    := $(BUILD_DIR)/test_crc_fast
ASAN_CRC_BIN    := $(BUILD_DIR)/test_crc_fast_asan
TEST_NOTIFY_BIN := $(BUILD_DIR)/test_notify
ASAN_NOTIFY_BIN := $(BUILD_DIR)/test_notify_asan
TEST_ADV_BIN    := $(BUILD_DIR)/test_adversarial_c
ASAN_ADV_BIN    := $(BUILD_DIR)/test_adversarial_c_asan

.PHONY: all test test-asan test-v2 test-v2-asan test-all clean

all: $(LIB)

$(BUILD_DIR):
	mkdir -p $(BUILD_DIR)

$(BUILD_DIR)/%.o: src/%.c $(HDRS) | $(BUILD_DIR)
	$(CC) $(CFLAGS) -c $< -o $@

$(LIB): $(OBJS)
	$(CC) $(LDFLAGS) $(OBJS) -o $@

$(TEST_BIN): src/tests/test_c_core.c $(LIB) $(HDRS) | $(BUILD_DIR)
	$(CC) $(CFLAGS) $< -L$(BUILD_DIR) -lpolydet -Wl,-rpath,'$$ORIGIN' -pthread -lrt -o $@

$(ASAN_BIN): src/tests/test_c_core.c $(SRCS) $(HDRS) | $(BUILD_DIR)
	$(CC) $(ASAN_CFLAGS) $(SRCS) $< $(ASAN_LDFLAGS) -o $@

$(TEST_CRC_BIN): src/tests/test_crc_fast.c $(LIB) $(HDRS) | $(BUILD_DIR)
	$(CC) $(CFLAGS) $< -L$(BUILD_DIR) -lpolydet -Wl,-rpath,'$$ORIGIN' -pthread -lrt -o $@

$(ASAN_CRC_BIN): src/tests/test_crc_fast.c $(SRCS) $(HDRS) | $(BUILD_DIR)
	$(CC) $(ASAN_CFLAGS) $(SRCS) $< $(ASAN_LDFLAGS) -o $@

$(TEST_NOTIFY_BIN): src/tests/test_notify.c $(LIB) $(HDRS) | $(BUILD_DIR)
	$(CC) $(CFLAGS) $< -L$(BUILD_DIR) -lpolydet -Wl,-rpath,'$$ORIGIN' -pthread -lrt -o $@

$(ASAN_NOTIFY_BIN): src/tests/test_notify.c $(SRCS) $(HDRS) | $(BUILD_DIR)
	$(CC) $(ASAN_CFLAGS) $(SRCS) $< $(ASAN_LDFLAGS) -o $@

$(TEST_ADV_BIN): src/tests/test_adversarial_c.c $(LIB) $(HDRS) | $(BUILD_DIR)
	$(CC) $(CFLAGS) $< -L$(BUILD_DIR) -lpolydet -Wl,-rpath,'$$ORIGIN' -pthread -lrt -o $@

$(ASAN_ADV_BIN): src/tests/test_adversarial_c.c $(SRCS) $(HDRS) | $(BUILD_DIR)
	$(CC) $(ASAN_CFLAGS) $(SRCS) $< $(ASAN_LDFLAGS) -o $@

test: $(TEST_BIN)
	./$(TEST_BIN)

test-asan: $(ASAN_BIN)
	./$(ASAN_BIN)

test-v2: $(TEST_CRC_BIN) $(TEST_NOTIFY_BIN) $(TEST_ADV_BIN)
	./$(TEST_CRC_BIN)
	./$(TEST_NOTIFY_BIN)
	./$(TEST_ADV_BIN)

test-v2-asan: $(ASAN_CRC_BIN) $(ASAN_NOTIFY_BIN) $(ASAN_ADV_BIN)
	./$(ASAN_CRC_BIN)
	./$(ASAN_NOTIFY_BIN)
	./$(ASAN_ADV_BIN)

test-all: test test-asan test-v2 test-v2-asan

clean:
	rm -rf $(BUILD_DIR)

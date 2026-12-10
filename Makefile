CC      := gcc
CFLAGS  := -std=c11 -D_POSIX_C_SOURCE=200809L -Wall -Wextra -Werror -O2 -fPIC -fvisibility=hidden -pthread -Iinclude
LDFLAGS := -shared -pthread -lrt

ASAN_CFLAGS  := -std=c11 -D_POSIX_C_SOURCE=200809L -Wall -Wextra -Werror -O1 -g -fno-omit-frame-pointer -fsanitize=address,undefined -pthread -Iinclude
ASAN_LDFLAGS := -fsanitize=address,undefined -pthread -lrt

BUILD_DIR := build
SRCS      := src/arena.c src/ring.c src/replay.c
OBJS      := $(BUILD_DIR)/arena.o $(BUILD_DIR)/ring.o $(BUILD_DIR)/replay.o
LIB       := $(BUILD_DIR)/libpolydet.so
TEST_BIN  := $(BUILD_DIR)/test_c_core
ASAN_BIN  := $(BUILD_DIR)/test_c_core_asan

.PHONY: all test test-asan clean

all: $(LIB)

$(BUILD_DIR):
	mkdir -p $(BUILD_DIR)

$(BUILD_DIR)/%.o: src/%.c src/polydet_internal.h include/polydet.h | $(BUILD_DIR)
	$(CC) $(CFLAGS) -c $< -o $@

$(LIB): $(OBJS)
	$(CC) $(LDFLAGS) $(OBJS) -o $@

$(TEST_BIN): src/tests/test_c_core.c $(LIB) src/polydet_internal.h include/polydet.h | $(BUILD_DIR)
	$(CC) $(CFLAGS) $< -L$(BUILD_DIR) -lpolydet -Wl,-rpath,'$$ORIGIN' -pthread -lrt -o $@

$(ASAN_BIN): src/tests/test_c_core.c $(SRCS) src/polydet_internal.h include/polydet.h | $(BUILD_DIR)
	$(CC) $(ASAN_CFLAGS) $(SRCS) $< $(ASAN_LDFLAGS) -o $@

test: $(TEST_BIN)
	./$(TEST_BIN)

test-asan: $(ASAN_BIN)
	./$(ASAN_BIN)

clean:
	rm -rf $(BUILD_DIR)

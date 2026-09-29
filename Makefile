CC ?= clang
CFLAGS ?= -O3 -Wall -Wextra -Iinclude -mavx2 -mfma -fopenmp -fPIC
LDFLAGS ?= -lm -fopenmp

SRC_DIR = src
INC_DIR = include
BIN_DIR = bin
LIB_DIR = lib
OBJ_DIR = build/obj
TEST_DIR = tests
BENCH_DIR = bench

OBJS = $(OBJ_DIR)/engine.o $(OBJ_DIR)/rewriter.o $(OBJ_DIR)/noyer_vec.o
LIB_SHARED = $(LIB_DIR)/libnoyer.so

TEST_BINS = $(BIN_DIR)/test_noyer_c \
            $(BIN_DIR)/test_lie_solvability \
            $(BIN_DIR)/test_symplectic_16 \
            $(BIN_DIR)/test_putnam_1986_b6

BENCH_BINS = $(BIN_DIR)/bench_sps \
             $(BIN_DIR)/bench_sps_16

ALL_TARGETS = $(LIB_SHARED) $(TEST_BINS) $(BENCH_BINS) $(BIN_DIR)/noyer_demo

.PHONY: all clean test build_test_fixtures constellation lint lint-c lint-py

all: $(BIN_DIR) $(LIB_DIR) $(OBJ_DIR) $(ALL_TARGETS)

$(BIN_DIR) $(LIB_DIR) $(OBJ_DIR):
	mkdir -p $@

$(OBJ_DIR)/engine.o: $(SRC_DIR)/engine.c $(INC_DIR)/engine.h $(INC_DIR)/noyer.h | $(OBJ_DIR)
	$(CC) $(CFLAGS) -c $(SRC_DIR)/engine.c -o $@

$(OBJ_DIR)/rewriter.o: $(SRC_DIR)/rewriter.c $(INC_DIR)/rewriter.h $(INC_DIR)/noyer.h | $(OBJ_DIR)
	$(CC) $(CFLAGS) -c $(SRC_DIR)/rewriter.c -o $@

$(OBJ_DIR)/noyer_vec.o: $(SRC_DIR)/noyer_vec.c $(INC_DIR)/noyer_vec.h $(INC_DIR)/noyer.h | $(OBJ_DIR)
	$(CC) $(CFLAGS) -c $(SRC_DIR)/noyer_vec.c -o $@

$(LIB_SHARED): $(OBJS) | $(LIB_DIR)
	$(CC) -shared $(OBJS) $(LDFLAGS) -o $@

$(BIN_DIR)/test_noyer_c: $(TEST_DIR)/test_noyer_c.c $(OBJS) | $(BIN_DIR)
	$(CC) $(CFLAGS) $(TEST_DIR)/test_noyer_c.c $(OBJS) $(LDFLAGS) -o $@

$(BIN_DIR)/test_lie_solvability: $(TEST_DIR)/test_lie_solvability.c $(OBJS) | $(BIN_DIR)
	$(CC) $(CFLAGS) $(TEST_DIR)/test_lie_solvability.c $(OBJS) $(LDFLAGS) -o $@

$(BIN_DIR)/test_symplectic_16: $(TEST_DIR)/test_symplectic_16.c $(OBJS) | $(BIN_DIR)
	$(CC) $(CFLAGS) $(TEST_DIR)/test_symplectic_16.c $(OBJS) $(LDFLAGS) -o $@

$(BIN_DIR)/test_putnam_1986_b6: $(TEST_DIR)/test_putnam_1986_b6.c $(OBJS) | $(BIN_DIR)
	$(CC) $(CFLAGS) $(TEST_DIR)/test_putnam_1986_b6.c $(OBJS) $(LDFLAGS) -o $@

$(BIN_DIR)/noyer_demo: $(SRC_DIR)/demo.c $(OBJS) | $(BIN_DIR)
	$(CC) $(CFLAGS) $(SRC_DIR)/demo.c $(OBJS) $(LDFLAGS) -o $@

$(BIN_DIR)/bench_sps: $(BENCH_DIR)/bench_sps.c $(OBJS) | $(BIN_DIR)
	$(CC) $(CFLAGS) -DNOYER_DIM=8 $(BENCH_DIR)/bench_sps.c $(OBJS) $(LDFLAGS) -o $@

$(BIN_DIR)/bench_sps_16: $(BENCH_DIR)/bench_sps.c $(OBJS) | $(BIN_DIR)
	$(CC) $(CFLAGS) -DNOYER_DIM=16 $(BENCH_DIR)/bench_sps.c $(OBJS) $(LDFLAGS) -o $@

constellation: $(BIN_DIR)/seethestars

$(BIN_DIR)/seethestars: vendor/constellation/constellation.c vendor/constellation/cJSON.c | $(BIN_DIR)
	$(CC) -O2 vendor/constellation/constellation.c vendor/constellation/cJSON.c \
		-Ivendor/constellation -I/usr/local/include -L/usr/local/lib \
		-lraylib -lGL -lX11 -lm -lpthread -ldl -DPLATFORM_DESKTOP -o $@

build_test_fixtures:
	@mkdir -p build/problems build/gen build/certs
	@uv run noyer compile problems/putnam_1986_b6.json --out build/problems/putnam_1986_b6.bin --export-c build/gen/putnam_1986_b6.c
	@uv run noyer compile problems/jacobson_dim8.json --out build/problems/jacobson_dim8.bin --export-c build/gen/jacobson_dim8.c

test: all build_test_fixtures $(TEST_BINS)
	@echo "Running test_noyer_c..."
	./$(BIN_DIR)/test_noyer_c
	@echo "Running test_lie_solvability..."
	./$(BIN_DIR)/test_lie_solvability
	@echo "Running test_symplectic_16..."
	./$(BIN_DIR)/test_symplectic_16
	@echo "Running test_putnam_1986_b6..."
	./$(BIN_DIR)/test_putnam_1986_b6
	@uv run python tests/test_deep_horizon.py
	@echo "All tests passed successfully!"

lint-c:
	@echo "Running strict C compiler check (-Werror)..."
	$(CC) $(CFLAGS) -Werror -c $(SRC_DIR)/engine.c -o /dev/null
	$(CC) $(CFLAGS) -Werror -c $(SRC_DIR)/rewriter.c -o /dev/null
	$(CC) $(CFLAGS) -Werror -c $(SRC_DIR)/noyer_vec.c -o /dev/null
	$(CC) $(CFLAGS) -Werror -c $(SRC_DIR)/demo.c -o /dev/null
	@echo "Running clang-tidy checks on C sources..."
	@clang-tidy src/engine.c src/rewriter.c src/noyer_vec.c src/demo.c -- -Iinclude -fopenmp -mavx2 -mfma
	@echo "C linting passed cleanly!"

lint-py:
	@echo "Running ruff linter and format checks..."
	uv run ruff check src/ tests/
	uv run ruff format --check src/ tests/
	@echo "Python linting passed cleanly!"

lint: lint-c lint-py
	@echo "All lint checks passed successfully!"

clean:
	rm -rf $(BIN_DIR) $(LIB_DIR) build/

CC ?= clang
CFLAGS ?= -O3 -Wall -Wextra -Isrc -mavx2 -mfma -fopenmp -fPIC
LDFLAGS ?= -lm -fopenmp

SRC_DIR = src
BIN_DIR = build/bin
LIB_DIR = build/lib
OBJ_DIR = build/obj
TEST_DIR = tests
BENCH_DIR = tests/bench

OBJS = $(OBJ_DIR)/noyer.o
LIB_SHARED = $(LIB_DIR)/libnoyer.so

TEST_BINS = $(BIN_DIR)/test_noyer_c \
            $(BIN_DIR)/test_lie_solvability \
            $(BIN_DIR)/test_symplectic_16 \
            $(BIN_DIR)/test_putnam_1986_b6 \
            $(BIN_DIR)/test_semigroup_c

BENCH_BINS = $(BIN_DIR)/bench_sps \
             $(BIN_DIR)/bench_sps_16

GUI_BIN = $(BIN_DIR)/noyer_gui

ALL_TARGETS = $(LIB_SHARED) $(TEST_BINS) $(BENCH_BINS) $(GUI_BIN)

.PHONY: all clean test build_test_fixtures constellation bench_sps bench_sps_16 puffer_noyer lint lint-c lint-py gui

all: $(BIN_DIR) $(LIB_DIR) $(OBJ_DIR) $(ALL_TARGETS)

$(BIN_DIR) $(LIB_DIR) $(OBJ_DIR):
	mkdir -p $@

$(OBJ_DIR)/noyer.o: $(SRC_DIR)/noyer.c $(SRC_DIR)/noyer.h | $(OBJ_DIR)
	$(CC) $(CFLAGS) -c $(SRC_DIR)/noyer.c -o $@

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

$(BIN_DIR)/test_semigroup_c: $(TEST_DIR)/test_semigroup_c.c $(OBJS) | $(BIN_DIR)
	$(CC) $(CFLAGS) $(TEST_DIR)/test_semigroup_c.c $(OBJS) $(LDFLAGS) -o $@

$(BIN_DIR)/bench_sps: $(BENCH_DIR)/bench_sps.c $(OBJS) | $(BIN_DIR)
	$(CC) $(CFLAGS) -DNOYER_DIM=8 $(BENCH_DIR)/bench_sps.c $(OBJS) $(LDFLAGS) -o $@

$(BIN_DIR)/bench_sps_16: $(BENCH_DIR)/bench_sps.c $(OBJS) | $(BIN_DIR)
	$(CC) $(CFLAGS) -DNOYER_DIM=16 $(BENCH_DIR)/bench_sps.c $(OBJS) $(LDFLAGS) -o $@

bench_sps: $(BIN_DIR)/bench_sps
bench_sps_16: $(BIN_DIR)/bench_sps_16

PUFFER_DIR ?= vendor/pufferlib
RAYLIB_DIR ?= $(PUFFER_DIR)/raylib-5.5_linux_amd64
RAYLIB_A    = $(RAYLIB_DIR)/lib/libraylib.a

constellation: $(BIN_DIR)/cache_data $(BIN_DIR)/seethestars

$(BIN_DIR)/cache_data: $(PUFFER_DIR)/src/constellation.c | $(BIN_DIR)
	$(CC) -O2 -I$(PUFFER_DIR)/src $(PUFFER_DIR)/src/constellation.c -DPUFFER_CACHE_DATA -o $@

$(RAYLIB_A):
	@echo "Fetching Raylib for Constellation..."
	@cd $(PUFFER_DIR) && ./build.sh constellation && rm -f seethestars

$(BIN_DIR)/seethestars: $(PUFFER_DIR)/src/constellation.c $(RAYLIB_A) | $(BIN_DIR)
	$(CC) -O2 -I$(PUFFER_DIR)/src -I$(PUFFER_DIR)/vendor -I$(RAYLIB_DIR)/include \
		$(PUFFER_DIR)/src/constellation.c $(RAYLIB_A) \
		-lGL -lm -lpthread -ldl -DPLATFORM_DESKTOP -o $@

$(BIN_DIR)/noyer_gui: $(SRC_DIR)/noyer_render.c $(SRC_DIR)/noyer_render.h $(RAYLIB_A) | $(BIN_DIR)
	$(CC) $(CFLAGS) -DNOYER_GUI_MAIN -I$(SRC_DIR) -I$(RAYLIB_DIR)/include \
		$(SRC_DIR)/noyer_render.c $(RAYLIB_A) \
		-lGL -lm -lpthread -ldl -o $@

gui: $(BIN_DIR)/noyer_gui

CUDA_HOME  ?= /usr/local/cuda
ENV_NAME   = noyer
ENV_HEADER = $(CURDIR)/src/noyer.h

NVCC       ?= nvcc
NVCC_FLAGS ?= -O2 --threads 0 -std=c++17 -arch=native \
              -DPUFFERLIB_BUILD_MAIN \
              -DENV_HEADER=\"$(ENV_HEADER)\" \
              -DENV_NAME=$(ENV_NAME) \
              -DPUFFER_ENV_NAME=\"$(ENV_NAME)\" \
              -Xcompiler=-DPLATFORM_DESKTOP \
              -Xcompiler=-fopenmp \
              -Xcompiler=-Wno-narrowing \
              -Xcompiler=-Wno-unreachable-code \
              --diag-suppress=2361 --diag-suppress=111 --diag-suppress=128

PUFFER_INCLUDES = -I$(PUFFER_DIR) \
                  -I$(PUFFER_DIR)/src \
                  -I$(PUFFER_DIR)/vendor \
                  -I$(RAYLIB_DIR)/include \
                  -I$(CUDA_HOME)/include \
                  -I$(CURDIR)/src

PUFFER_LDFLAGS  = -L$(CUDA_HOME)/lib64 \
                  $(RAYLIB_A) \
                  -lcudart -lnccl -lnvidia-ml -lcublas -lcusolver -lcurand \
                  -lm -lpthread -lomp5 -lGL

$(BIN_DIR)/puffer_noyer: $(SRC_DIR)/noyer.h $(SRC_DIR)/noyer.c $(RAYLIB_A) config/default.ini config/noyer.ini | $(BIN_DIR)
	@if [ -x "$$(which $(NVCC))" ]; then \
		$(NVCC) $(NVCC_FLAGS) $(PUFFER_INCLUDES) $(PUFFER_DIR)/src/pufferl.cu $(PUFFER_LDFLAGS) -o $@; \
	else \
		echo "NVCC not found, skipping puffer_noyer"; \
	fi

puffer_noyer: $(BIN_DIR)/puffer_noyer

build_test_fixtures:
	@mkdir -p build/problems build/gen build/certs
	@uv run noyer compile problems/putnam_1986_b6.json --out build/problems/putnam_1986_b6.bin --export-c build/gen/putnam_1986_b6.c
	@uv run noyer compile problems/jacobson_dim8.json --out build/problems/jacobson_dim8.bin --export-c build/gen/jacobson_dim8.c
	@uv run noyer compile problems/boolean_and_logic_monoid_dim8.json --out build/problems/boolean_and_logic_monoid_dim8.bin --export-c build/gen/boolean_and_logic_monoid_dim8.c

test: all build_test_fixtures $(TEST_BINS)
	@echo "Running test_noyer_c..."
	./$(BIN_DIR)/test_noyer_c
	@echo "Running test_lie_solvability..."
	./$(BIN_DIR)/test_lie_solvability
	@echo "Running test_symplectic_16..."
	./$(BIN_DIR)/test_symplectic_16
	@echo "Running test_putnam_1986_b6..."
	./$(BIN_DIR)/test_putnam_1986_b6
	@echo "Running test_semigroup_c..."
	./$(BIN_DIR)/test_semigroup_c
	@uv run python -m unittest discover tests/
	@echo "All tests passed successfully!"

lint-c:
	@echo "Running strict C compiler check (-Werror)..."
	$(CC) $(CFLAGS) -Werror -c $(SRC_DIR)/noyer.c -o /dev/null
	@echo "Running clang-tidy checks on C sources..."
	@clang-tidy src/noyer.c -- -Isrc -fopenmp -mavx2 -mfma
	@echo "C linting passed cleanly!"

lint-py:
	@echo "Running ruff linter and format checks..."
	uv run ruff check src/ tests/
	uv run ruff format --check src/ tests/
	@echo "Python linting passed cleanly!"

lint: lint-c lint-py
	@echo "All lint checks passed successfully!"

clean:
	rm -rf build/

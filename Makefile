CC ?= clang
CFLAGS ?= -O3 -Wall -Wextra -Isrc -mavx2 -mfma -fopenmp -fPIC
LDFLAGS ?= -lm -fopenmp

NVCC ?= nvcc
NVCCFLAGS ?= -O3 -arch=native -Xcompiler -fPIC -Isrc

SRC_DIR = src
BIN_DIR = build/bin
LIB_DIR = build/lib
OBJ_DIR = build/obj
TEST_DIR = tests

RAYLIB_DIR ?= vendor/raylib
RAYLIB_A    = $(RAYLIB_DIR)/lib/libraylib.a

GUI_BIN = $(BIN_DIR)/serrex_gui
CUDA_LIB = $(LIB_DIR)/libserrex_cuda_swarm.so

ALL_TARGETS = $(GUI_BIN) $(CUDA_LIB)

.PHONY: all clean test build_test_fixtures gui cuda_swarm lint lint-c lint-py

all: $(BIN_DIR) $(LIB_DIR) $(OBJ_DIR) $(ALL_TARGETS)

$(BIN_DIR) $(LIB_DIR) $(OBJ_DIR):
	mkdir -p $@

$(BIN_DIR)/serrex_gui: $(SRC_DIR)/serrex_render.c $(SRC_DIR)/serrex_render.h $(RAYLIB_A) | $(BIN_DIR)
	$(CC) $(CFLAGS) -DSERREX_GUI_MAIN -I$(SRC_DIR) -I$(RAYLIB_DIR)/include \
		$(SRC_DIR)/serrex_render.c $(RAYLIB_A) \
		-lGL -lm -lpthread -ldl -o $@

gui: $(BIN_DIR)/serrex_gui
cuda_swarm: $(CUDA_LIB)

$(CUDA_LIB): $(SRC_DIR)/serrex_cuda_swarm.cu $(SRC_DIR)/serrex_cuda_swarm.h | $(LIB_DIR)
	@echo "Compiling Native CUDA Cayley Search Engine ($@)..."
	$(NVCC) $(NVCCFLAGS) -shared -lcublas $< -o $@

build_test_fixtures:
	@mkdir -p build/problems build/gen build/certs
	@uv run serrex compile problems/putnam_1986_b6.json --out build/problems/putnam_1986_b6.bin --export-c build/gen/putnam_1986_b6.c
	@uv run serrex compile problems/jacobson_dim8.json --out build/problems/jacobson_dim8.bin --export-c build/gen/jacobson_dim8.c
	@uv run serrex compile problems/boolean_and_logic_monoid_dim8.json --out build/problems/boolean_and_logic_monoid_dim8.bin --export-c build/gen/boolean_and_logic_monoid_dim8.c

test: build_test_fixtures
	@uv run python -m unittest discover tests/
	@echo "All tests passed successfully!"

lint-c:
	@echo "Running strict C compiler check on serrex_render.c (-Werror)..."
	@$(CC) $(CFLAGS) -Werror -I$(RAYLIB_DIR)/include -c $(SRC_DIR)/serrex_render.c -o /dev/null
	@echo "C linting passed cleanly!"

lint-py:
	@echo "Running ruff linter and format checks..."
	@uv run ruff check src/ utils/ tests/
	@uv run ruff format --check src/ utils/ tests/
	@echo "Python linting passed cleanly!"

lint: lint-c lint-py
	@echo "All lint checks passed successfully!"

clean:
	rm -rf build/


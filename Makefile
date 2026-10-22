export PATH := $(CURDIR)/.bin:$(CURDIR)/.venv/bin:$(HOME)/.local/bin:$(PATH)

CC ?= clang
CFLAGS ?= -O3 -march=native -mtune=native -Wall -Wextra -Werror -Isrc -mavx2 -mfma -fopenmp -fPIC -ffast-math
LDFLAGS ?= -lm -fopenmp

NVCC ?= nvcc
NVCCFLAGS ?= -O3 -arch=native --use_fast_math --extra-device-vectorization \
             -Xptxas -O3 \
             -Xcompiler -O3,-fPIC,-march=native,-ffast-math,-Wall,-Wextra \
             -Isrc

SRC_DIR = src
BIN_DIR = build/bin
LIB_DIR = build/lib
OBJ_DIR = build/obj
TEST_DIR = tests

CUDA_LIB = $(LIB_DIR)/libserrex_cuda_swarm.so

ALL_TARGETS = $(CUDA_LIB)

.PHONY: all build clean test build_test_fixtures cuda_swarm lint lint-py lint-c lint-cuda

all: $(BIN_DIR) $(LIB_DIR) $(OBJ_DIR) $(ALL_TARGETS)

build: all

$(BIN_DIR) $(LIB_DIR) $(OBJ_DIR):
	mkdir -p $@

cuda_swarm: $(CUDA_LIB)

$(CUDA_LIB): $(SRC_DIR)/serrex_cuda_swarm.cu $(SRC_DIR)/serrex.h | $(LIB_DIR)
	@echo "Compiling Native CUDA Cayley Search Engine ($@)..."
	$(NVCC) $(NVCCFLAGS) -shared -lcublas $< -o $@

UV ?= uv run --no-sync

build_test_fixtures:
	@mkdir -p build/problems build/gen build/certs
	@$(UV) serrex compile problems/putnam_1986_b6.json --out build/problems/putnam_1986_b6.bin --export-c build/gen/putnam_1986_b6.c
	@$(UV) serrex compile problems/jacobson_dim8.json --out build/problems/jacobson_dim8.bin --export-c build/gen/jacobson_dim8.c
	@$(UV) serrex compile problems/boolean_and_logic_monoid_dim8.json --out build/problems/boolean_and_logic_monoid_dim8.bin --export-c build/gen/boolean_and_logic_monoid_dim8.c

test: cuda_swarm build_test_fixtures
	@$(UV) python -m unittest discover tests/
	@echo "All tests passed successfully!"

lint-py:
	@echo "Running ruff linter and format checks..."
	@$(UV) ruff check src/ tests/
	@$(UV) ruff format --check src/ tests/
	@echo "Python linting passed cleanly!"

lint-c:
	@echo "Running strict C/C++ header syntax & warning checks (clang)..."
	@$(CC) -fsyntax-only -Wall -Wextra -Werror -Isrc $(SRC_DIR)/serrex.h
	@echo "C/C++ header diagnostics passed cleanly (0 errors, 0 warnings)!"

lint-cuda:
	@echo "Running strict CUDA compiler linting & diagnostics (nvcc -Werror)..."
	@$(NVCC) $(NVCCFLAGS) -Werror all-warnings -lcublas -shared $(SRC_DIR)/serrex_cuda_swarm.cu -o /dev/null
	@echo "CUDA static diagnostics passed cleanly (0 errors, 0 warnings)!"

lint: lint-py lint-c lint-cuda
	@echo "All lint checks (Python, C, and CUDA) passed successfully!"

clean:
	rm -rf build/


NVCC ?= /usr/local/cuda-11.8/bin/nvcc
ARCH ?= sm_75
HDF5_INC ?= /home/suzunik/anaconda3/include
HDF5_LIB ?= /home/suzunik/anaconda3/lib

S3_FLAGS := $(shell if [ \( -f "$(HDF5_INC)/curl/curl.h" -o -f "/usr/include/x86_64-linux-gnu/curl/curl.h" -o -f "/usr/include/curl/curl.h" \) -a \( -f "/usr/include/openssl/hmac.h" -o -f "$(HDF5_INC)/openssl/hmac.h" \) ]; then echo "-DHAVE_S3_VFD -lcurl -lcrypto"; fi)

all: bin/methane-swath-gpu

bin/methane-swath-gpu: cuda/methane_swath_gpu.cu cuda/df64.cuh cuda/rt_core_swir_nir.cuh cuda/rt_vector_3stokes.cuh cuda/mie_junge_tables.cuh cuda/s5p_swir_hdf5.hpp cuda/s5p_s3_vfd.hpp cuda/nc4_ch4_writer.hpp cuda/met_profiles.hpp
	@mkdir -p bin
	$(NVCC) -O3 -arch=$(ARCH) -std=c++17 \
		-I$(HDF5_INC) -L$(HDF5_LIB) -Xlinker -rpath,$(HDF5_LIB) \
		cuda/methane_swath_gpu.cu -o bin/methane-swath-gpu -lcublas -lhdf5 -lz -lpthread $(S3_FLAGS)

clean:
	rm -f bin/methane-swath-gpu bin/libvoigt_lut.so

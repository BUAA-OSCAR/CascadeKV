// SPDX-License-Identifier: Apache-2.0
// COREX SeparateKV. Single stream, pinned host memory, no SSD I/O or vLLM.
#include "corex/backend.h"
#include <sys/mman.h>
#include <algorithm>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <vector>

using namespace cascadekv::device;
using Clock = std::chrono::steady_clock;
static void check(int rc) {
  if (rc) {
    std::fprintf(stderr, "COREX error %d: %s\n", rc, cudaGetErrorString(cudaError_t(rc)));
    std::exit(1);
  }
}
static void require(bool value) {
  if (!value) {
    std::fprintf(stderr, "byte check failed\n");
    std::exit(2);
  }
}
constexpr size_t MiB = 1u << 20;
constexpr int page = 16;
static cudaStream_t stream;
static int gpu;

template <typename F>
void measure(const char* name, int tile, size_t bytes, int calls, F run) {
  for (int i = 0; i < 5; ++i) run();
  check(cudaStreamSynchronize(stream));
  std::vector<double> wall, submit;
  for (int i = 0; i < 31; ++i) {
    auto a = Clock::now();
    run();
    auto b = Clock::now();
    check(cudaStreamSynchronize(stream));
    auto c = Clock::now();
    wall.push_back(std::chrono::duration<double,std::micro>(c-a).count());
    submit.push_back(std::chrono::duration<double,std::micro>(b-a).count());
  }
  std::sort(wall.begin(), wall.end());
  std::sort(submit.begin(), submit.end());
  std::printf("%d,%s,%d,%zu,%d,%.3f,%.3f,%.3f,%.3f\n", gpu, name, tile,
              bytes, calls, submit[15], wall[15], wall[29],
              bytes * 1e6 / wall[15] / (1024 * MiB));
}

void run_case(int tile, size_t size, bool full, int layers = 40) {
  const int count = 2 * layers;
  const int width = tile * 1024 / page;
  const size_t stride = page * width;
  const size_t total = count * stride * 16;
  const size_t bytes = full ? total : size;
  require(bytes <= total);
  auto host = static_cast<char*>(mmap(nullptr, total, PROT_READ|PROT_WRITE,
                  MAP_PRIVATE|MAP_ANONYMOUS,-1,0));
  require(host != MAP_FAILED);
  for (size_t j = 0; j < total; ++j) host[j] = (j * 37 + j/177 + j/8999) % 251;
  check(cudaHostRegister(host,total,0));
  char *device = nullptr, *tmp = nullptr;
  check(cudaMalloc(reinterpret_cast<void**>(&device),total));
  check(cudaMalloc(reinterpret_cast<void**>(&tmp),total));
  cascadekv::Geometry g{};
  g.layout = cascadekv::DeviceLayout::SeparateKV;
  g.layers = layers;
  g.page = page;
  g.width = width;
  g.pools.resize(count);
  auto* ptrs = g.pools.data();
  int64_t slots[256];
  for (int i = 0; i < count; ++i) ptrs[i] = uintptr_t(device) + i * stride * 16;
  for (int i = 0; i < 256; ++i) slots[i] = ((i / page * 7 + 3) % 16) * page + i % page;
  std::vector<char> copy(total);
  auto verify = [&](size_t off, size_t len, int skip) {
    check(cudaStreamSynchronize(stream));
    check(cudaMemcpy(copy.data(),device,total,cudaMemcpyDeviceToHost));
    for (size_t t = 0; t < total / stride; ++t) {
      size_t p = t / count;
      size_t dst = ((t % count) * 16 + slots[p*page] / page) * stride;
      size_t start = t * stride;
      for (size_t j = 0; j < stride; ++j) {
        bool touched = start+j >= off && start+j < off+len && p*page >= size_t(skip);
        require(copy[dst+j] == (touched ? host[start+j] : 0));
      }
    }
  };
  auto clear = [&]{ check(cudaMemsetAsync(device,0,total,stream)); };
  auto check_snapshot = [&]{
    check(cudaStreamSynchronize(stream));
    check(cudaMemcpy(copy.data(),tmp,total,cudaMemcpyDeviceToHost));
    require(!std::memcmp(copy.data(),host,total));
  };
  auto release = [&]{
    check(cudaFree(device)); check(cudaFree(tmp));
    check(cudaHostUnregister(host)); munmap(host,total);
  };
  if (layers != 40) {
    // Exercise the worker's defaults, including an entire final K/V pair
    // and a chunk boundary that falls inside a physical page.
    auto* profile = std::tmpfile();
    require(profile != nullptr);
    require(std::fputs("{}", profile) >= 0 && std::fflush(profile) == 0);
    g.profile = "/proc/self/fd/" + std::to_string(fileno(profile));
    Layout layout;
    layout.init(g);
    layout.shards = 8;
    std::fclose(profile);
    const bool fused = layers <= 128;
    require(layout.gather == fused && layout.scratch == fused);
    require(layout.scratch_bytes() == (fused ? total : 0));
    TransferBlock block{host,slots,256,0,0,0};
    clear();
    for (size_t off = 0; off < total; off += MiB) {
      size_t len = std::min(MiB, total - off);
      check(restore_planes(ptrs,layers,page,width,block,{off,len},8,0,stream,
                           layout.policy,fused ? tmp : nullptr,layout.scratch_bytes()));
      require(block.copies == (fused ? 1 : len / stride));
    }
    verify(0,total,0);
    if (fused) {
      clear();
      check(restore_planes(ptrs,layers,page,width,block,{0,total},8,0,stream,
                           layout.policy,tmp,layout.scratch_bytes()));
      require(block.copies == 1);
      verify(0,total,0);
    }
    check(cudaMemsetAsync(tmp,0,total,stream));
    check(layout.save(g,{},slots,tmp,stream));
    check_snapshot();
    std::fprintf(stderr, "PASS %d layers: %s\n", layers,
                 fused ? "staged scatter + SM gather" : "DMA restore + DMA snapshot");
    if (layers == 80) {
      for (bool sm : {false, true}) {
        auto policy = sm ? PlaneRestore::Staged : PlaneRestore::Dma;
        measure(sm ? "q72_h2d_sm" : "q72_dma",tile,MiB,sm ? 2 : MiB/stride,[&]{
          check(restore_planes(ptrs,layers,page,width,block,{0,MiB},8,0,stream,
                               policy,tmp,total));
        });
        layout.gather = sm;
        measure(sm ? "q72_gather_sm" : "q72_gather_dma",tile,total,
                sm ? 1 : total/stride,[&]{ check(layout.save(g,{},slots,tmp,stream)); });
        check_snapshot();
      }
    }
    release();
    return;
  }
  auto dma = [&]{
    uint64_t n = 0;
    check(transfer_planes<false>(ptrs,layers,page,width,slots,host,0,bytes,0,2,2,0,stream,n));
    require(n == (bytes + stride - 1)/stride);
  };
  auto staged = [&]{
    check(cudaMemcpyAsync(tmp,host,bytes,cudaMemcpyHostToDevice,stream));
    check(corex_planes(false,ptrs,layers,page,width,slots,tmp,0,bytes,0,stream));
  };
  clear(); dma(); verify(0,bytes,0);
  clear(); staged(); verify(0,bytes,0);
  measure("dma",tile,bytes,(bytes+stride-1)/stride,dma);
  measure("h2d_sm",tile,bytes,2,staged);
  if (full) {
    auto gather_dma = [&]{
      uint64_t n = 0;
      check(transfer_planes<true>(ptrs,layers,page,width,slots,tmp,0,total,0,2,2,0,stream,n));
      require(n == 1280);
    };
    auto gather = [&]{
      check(corex_planes(true,ptrs,layers,page,width,slots,tmp,0,total,0,stream));
    };
    check(cudaMemsetAsync(tmp,0,total,stream)); gather_dma(); check_snapshot();
    check(cudaMemsetAsync(tmp,0,total,stream)); gather(); check_snapshot();
    measure("gather_dma",tile,total,1280,gather_dma);
    measure("gather_sm",tile,total,1,gather);
    size_t off = stride - 16, len = 2 * MiB + 32;
    TransferBlock block{host,slots,256,page,0,0};
    for (auto mode : {PlaneRestore::Auto, PlaneRestore::Dma,
                      PlaneRestore::Staged}) {
      clear();
      check(restore_planes(ptrs,layers,page,width,block,{off,len},2,0,stream,
                           mode,tmp,total));
      verify(off,len,page);
      check(restore_planes(ptrs,layers,page,width,block,{0,MiB},2,0,stream,
                           mode,tmp,total));
      require(block.copies == 0);
    }
    block.skip = 1;
    require(restore_planes(ptrs,layers,page,width,block,{0,MiB},2,0,stream,
                           PlaneRestore::Auto,tmp,total) == cudaErrorInvalidValue);
    block.skip = 0;
    require(restore_planes(ptrs,layers,page,width,block,{0,MiB},2,0,stream,
                           PlaneRestore::Auto,tmp,MiB-1) == cudaErrorInvalidValue);
    // A short tail uses DMA even on a stream which has a scratch buffer.
    clear();
    check(restore_planes(ptrs,layers,page,width,block,{0,MiB},2,0,stream,
                         PlaneRestore::Auto,tmp,MiB));
    require(block.copies == 1);
    check(restore_planes(ptrs,layers,page,width,block,{MiB,2*stride},2,0,stream,
                         PlaneRestore::Auto,tmp,MiB));
    require(block.copies == 2);
    verify(0,MiB+2*stride,0);
  }
  release();
}

int main(int argc, char** argv) {
  std::setbuf(stdout,nullptr);
  gpu = argc > 1 ? std::atoi(argv[1]) : 0;
  check(cudaSetDevice(gpu));
  check(cudaStreamCreateWithFlags(&stream,cudaStreamNonBlocking));
  std::puts("gpu,mode,tile_kib,bytes,calls,submit_us,median_us,p95_us,gib_s");
  for (int layers : {80,128,129}) run_case(4,0,true,layers);
  run_case(16,MiB,false);
  run_case(16,0,true);
  for (int kb : {16,32,64,128,256,512,2048,4096}) run_case(16,kb*1024,false);
  for (int tile : {4,8,32,64,128,256}) run_case(tile,MiB,false);
  check(cudaStreamDestroy(stream));
}

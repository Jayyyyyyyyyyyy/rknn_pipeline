#pragma once
// dma-buf 缓冲(分配 + mmap + CPU cache 同步),从 rga_sink.h 拆出:
// 与 sink 逻辑无关的底层资源类,后续解码器/编码器需要 CPU 可见 dma-buf 时可复用。
#include <cerrno>
#include <cstddef>
#include <cstring>
#include <fcntl.h>
#include <linux/dma-buf.h>
#include <linux/dma-heap.h>
#include <string>
#include <sys/ioctl.h>
#include <sys/mman.h>
#include <unistd.h>

namespace rk {
inline void dma_buf_sync(int fd, bool begin) {
  struct dma_buf_sync s{};
  s.flags = begin ? DMA_BUF_SYNC_START : DMA_BUF_SYNC_END;
  s.flags |= DMA_BUF_SYNC_RW;
  ioctl(fd, DMA_BUF_IOCTL_SYNC, &s);
}
}  // namespace rk

// 任意大小 dma-buf(分配 + mmap + cpu cache 同步)
class DmaBuffer {
 public:
  ~DmaBuffer() { free(); }
  bool alloc(size_t bytes, std::string* err) {
    int heap = open("/dev/dma_heap/system", O_RDWR);
    if (heap < 0) heap = open("/dev/rk-dma-heap", O_RDWR);
    if (heap < 0) {
      if (err) *err = std::string("open dma_heap: ") + strerror(errno);
      return false;
    }
    struct dma_heap_allocation_data d{};
    d.len = bytes;
    d.fd_flags = O_RDWR | O_CLOEXEC;
    if (ioctl(heap, DMA_HEAP_IOCTL_ALLOC, &d) != 0) {
      close(heap);
      if (err) *err = std::string("dma_heap alloc: ") + strerror(errno);
      return false;
    }
    close(heap);
    fd_ = (int)d.fd;
    void* m = mmap(nullptr, bytes, PROT_READ | PROT_WRITE, MAP_SHARED, fd_, 0);
    if (m == MAP_FAILED) {
      close(fd_); fd_ = -1;
      if (err) *err = std::string("dma_heap mmap: ") + strerror(errno);
      return false;
    }
    va_ = (uint8_t*)m;
    size_ = bytes;
    return true;
  }
  void sync(bool begin) const { rk::dma_buf_sync(fd_, begin); }
  int fd() const { return fd_; }
  uint8_t* va() const { return va_; }
  size_t size() const { return size_; }
  void free_now() { free(); }

 private:
  void free() {
    if (va_) { munmap(va_, size_); va_ = nullptr; }
    if (fd_ >= 0) { close(fd_); fd_ = -1; }
  }
  int fd_ = -1;
  uint8_t* va_ = nullptr;
  size_t size_ = 0;
};

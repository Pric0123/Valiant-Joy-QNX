// Shared ABI between the /dev/edgeai resource manager and its clients.
//
// The inference service is a QNX resource manager, so a client reaches the
// model through the same open/devctl path it would use for a device driver.
// The interesting consequence is in the reply: a devctl is a MsgSend, and QNX
// runs the receiving thread at the sender's priority, so the struct below can
// report both priorities and they are the same number.

#ifndef EDGEAI_H_
#define EDGEAI_H_

#include <devctl.h>
#include <stdint.h>

#define EDGEAI_PATH "/dev/edgeai"

struct edgeai_infer {
  // in
  uint32_t tile;          // which fixture tile to run
  uint32_t flags;         // reserved, must be 0
  // out
  double latency_ms;      // time around Session::Run, measured server-side
  int32_t argmax;         // class index of the largest logit
  int32_t client_priority; // sender's priority, from the message info
  int32_t server_priority; // the serving thread's own priority during the call
  int32_t served_by;       // thread id of the pool thread that answered
  uint32_t served_total;   // inferences this server has run since startup
  float logits[10];        // the whole output tensor, so a client can verify it
};

// Transfer both directions: the request carries the tile, the reply the result.
#define DCMD_EDGEAI_INFER __DIOTF(_DCMD_MISC, 1, struct edgeai_infer)

#endif  // EDGEAI_H_

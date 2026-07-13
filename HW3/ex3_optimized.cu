/* CUDA 10.2 has a bug that prevents including <cuda/atomic> from two separate
 * object files. As a workaround, we include ex2.cu directly here. */
#include "ex2.cu"

#include <cassert>

#include <sys/types.h>
#include <sys/socket.h>
#include <netinet/in.h>
#include <arpa/inet.h>

#include <infiniband/verbs.h>

#include <cstddef>

#define HEAD_OFFSET   offsetof(cpu_gpu_ring<request_slot>, head)
#define TAIL_OFFSET   offsetof(cpu_gpu_ring<request_slot>, tail)
#define SLOTS_OFFSET  sizeof(cpu_gpu_ring<request_slot>)

struct queue_connection_info {
    uint64_t req_q_addr;
    uint32_t req_q_rkey;
    uint64_t resp_q_addr;
    uint32_t resp_q_rkey;
    uint64_t images_in_addr;
    uint32_t images_in_rkey;
    uint64_t images_out_addr;
    uint32_t images_out_rkey;
    uint32_t queue_capacity;
};


class server_rpc_context : public rdma_server_context {
 private:
    std::unique_ptr<queue_server> gpu_context;

 public:
    explicit server_rpc_context(uint16_t tcp_port) : rdma_server_context(tcp_port),
        gpu_context(create_queues_server(256))
    {
    }

    virtual void event_loop() override
    {
        /* so the protocol goes like this:
         * 1. we'll wait for a CQE indicating that we got an Send request from the client.
         *    this tells us we have new work to do. The wr_id we used in post_recv tells us
         *    where the request is.
         * 2. now we send an RDMA Read to the client to retrieve the request.
         *    we will get a completion indicating the read has completed.
         * 3. we process the request on the GPU.
         * 4. upon completion, we send an RDMA Write with immediate to the client with
         *    the results.
         */
        rpc_request* req;
        uchar *img_in;
        uchar *img_out;

        bool terminate = false, got_last_cqe = false;

        while (!terminate || !got_last_cqe) {
            // Step 1: Poll for CQE
            struct ibv_wc wc;
            int ncqes = ibv_poll_cq(cq, 1, &wc);
            if (ncqes < 0) {
                perror("ibv_poll_cq() failed");
                exit(1);
            }
            if (ncqes > 0) {
		VERBS_WC_CHECK(wc);

                switch (wc.opcode) {
                case IBV_WC_RECV:
                    /* Received a new request from the client */
                    req = &requests[wc.wr_id];
                    img_in = &images_in[wc.wr_id * IMG_SZ];

                    /* Terminate signal */
                    if (req->request_id == -1) {
                        printf("Terminating...\n");
                        terminate = true;
                        goto send_rdma_write;
                    }

                    /* Step 2: send RDMA Read to client to read the input */
                    post_rdma_read(
                        img_in,             // local_src
                        req->input_length,  // len
                        mr_images_in->lkey, // lkey
                        req->input_addr,    // remote_dst
                        req->input_rkey,    // rkey
                        wc.wr_id);          // wr_id
                    break;

                case IBV_WC_RDMA_READ:
                    /* Completed RDMA read for a request */
                    req = &requests[wc.wr_id];
                    img_in = &images_in[wc.wr_id * IMG_SZ];
                    img_out = &images_out[wc.wr_id * IMG_SZ];

                    // Step 3: Process on GPU
                    while(!gpu_context->enqueue(wc.wr_id, img_in, img_out)){};
		    break;
                    
                case IBV_WC_RDMA_WRITE:
                    /* Completed RDMA Write - reuse buffers for receiving the next requests */
                    post_recv(wc.wr_id % OUTSTANDING_REQUESTS);

		    if (terminate)
			got_last_cqe = true;

                    break;
                default:
                    printf("Unexpected completion\n");
                    assert(false);
                }
            }

            // Dequeue completed GPU tasks
            int dequeued_img_id;
            if (gpu_context->dequeue(&dequeued_img_id)) {
                req = &requests[dequeued_img_id];
                img_out = &images_out[dequeued_img_id * IMG_SZ];

send_rdma_write:
                // Step 4: Send RDMA Write with immediate to client with the response
		post_rdma_write(
                    req->output_addr,                       // remote_dst
                    terminate ? 0 : req->output_length,     // len
                    req->output_rkey,                       // rkey
                    terminate ? 0 : img_out,                // local_src
                    mr_images_out->lkey,                    // lkey
                    dequeued_img_id + OUTSTANDING_REQUESTS, // wr_id
                    (uint32_t*)&req->request_id);           // immediate
            }
        }
    }
};

class client_rpc_context : public rdma_client_context {
 private:
    uint32_t requests_sent = 0;
    uint32_t send_cqes_received = 0;

    struct ibv_mr *mr_images_in; /* Memory region for input images */
    struct ibv_mr *mr_images_out; /* Memory region for output images */
 public:
    explicit client_rpc_context(uint16_t tcp_port) : rdma_client_context(tcp_port)
    {
    }

    ~client_rpc_context()
    {
        kill();
    }

    virtual void set_input_images(uchar *images_in, size_t bytes) override
    {
        /* register a memory region for the input images. */
        mr_images_in = ibv_reg_mr(pd, images_in, bytes, IBV_ACCESS_REMOTE_READ);
        if (!mr_images_in) {
            perror("ibv_reg_mr() failed for input images");
            exit(1);
        }
    }

    virtual void set_output_images(uchar *images_out, size_t bytes) override
    {
        /* register a memory region for the output images. */
        mr_images_out = ibv_reg_mr(pd, images_out, bytes, IBV_ACCESS_LOCAL_WRITE | IBV_ACCESS_REMOTE_WRITE);
        if (!mr_images_out) {
            perror("ibv_reg_mr() failed for output images");
            exit(1);
        }
    }

    virtual bool enqueue(int img_id, uchar *img_in, uchar *img_out) override
    {
        if (requests_sent - send_cqes_received == OUTSTANDING_REQUESTS)
            return false;

        struct ibv_sge sg; /* scatter/gather element */
        struct ibv_send_wr wr; /* WQE */
        struct ibv_send_wr *bad_wr; /* ibv_post_send() reports bad WQEs here */

        /* step 1: send request to server using Send operation */
        
        struct rpc_request *req = &requests[requests_sent % OUTSTANDING_REQUESTS];
        req->request_id = img_id;
        req->input_rkey = img_in ? mr_images_in->rkey : 0;
        req->input_addr = (uintptr_t)img_in;
        req->input_length = IMG_SZ;
        req->output_rkey = img_out ? mr_images_out->rkey : 0;
        req->output_addr = (uintptr_t)img_out;
        req->output_length = IMG_SZ;

        /* RDMA send needs a gather element (local buffer)*/
        memset(&sg, 0, sizeof(struct ibv_sge));
        sg.addr = (uintptr_t)req;
        sg.length = sizeof(*req);
        sg.lkey = mr_requests->lkey;

        /* WQE */
        memset(&wr, 0, sizeof(struct ibv_send_wr));
        wr.wr_id = img_id; /* helps identify the WQE */
        wr.sg_list = &sg;
        wr.num_sge = 1;
        wr.opcode = IBV_WR_SEND;
        wr.send_flags = IBV_SEND_SIGNALED; /* always set this in this excersize. generates CQE */

        /* post the WQE to the HCA to execute it */
        if (ibv_post_send(qp, &wr, &bad_wr)) {
            perror("ibv_post_send() failed");
            exit(1);
        }

        ++requests_sent;

        return true;
    }

    virtual bool dequeue(int *img_id) override
    {
        /* When WQE is completed we expect a CQE */
        /* We also expect a completion of the RDMA Write with immediate operation from the server to us */
        /* The order between the two is not guarenteed */

        struct ibv_wc wc; /* CQE */
        int ncqes = ibv_poll_cq(cq, 1, &wc);
        if (ncqes < 0) {
            perror("ibv_poll_cq() failed");
            exit(1);
        }
        if (ncqes == 0)
            return false;

	VERBS_WC_CHECK(wc);

        switch (wc.opcode) {
        case IBV_WC_SEND:
            ++send_cqes_received;
            return false;
        case IBV_WC_RECV_RDMA_WITH_IMM:
            *img_id = wc.imm_data;
            break;
        default:
            printf("Unexpected completion type\n");
            assert(0);
        }

        /* step 2: post receive buffer for the next RPC call (next RDMA write with imm) */
        post_recv();

        return true;
    }

    void kill()
    {
        while (!enqueue(-1, // Indicate termination
                       NULL, NULL)) ;
        int img_id = 0;
        bool dequeued;
        do {
            dequeued = dequeue(&img_id);
        } while (!dequeued || img_id != -1);
    }
};

class server_queues_context : public rdma_server_context {
 private:
    std::unique_ptr<queue_server> server;

    /* TODO: add memory region(s) for CPU-GPU queues */
    struct ibv_mr *mr_req_queue;
    struct ibv_mr *mr_resp_queue;

 public:
    explicit server_queues_context(uint16_t tcp_port) : rdma_server_context(tcp_port),
        server(create_queues_server(256))
    {
        /* TODO Initialize additional server MRs as needed. */
        mr_req_queue = ibv_reg_mr(pd, server->req_q_buf, server->req_bytes, 
                                    IBV_ACCESS_LOCAL_WRITE | IBV_ACCESS_REMOTE_READ | IBV_ACCESS_REMOTE_WRITE);
        if (!mr_req_queue){
            perror("ibv_reg_mr() failed for request queue");
            exit(1);
        }

        mr_resp_queue = ibv_reg_mr(pd, server->resp_q_buf, server->resp_bytes,
                                    IBV_ACCESS_LOCAL_WRITE | IBV_ACCESS_REMOTE_READ | IBV_ACCESS_REMOTE_WRITE);
        if (!mr_resp_queue){
            perror("ibv_reg_mr() failed for response queue");
            exit(1);
        }
        /* TODO Exchange rkeys, addresses, and necessary information (e.g.
         * number of queues) with the client */
        queue_connection_info q_info;
        q_info.req_q_addr = (uint64_t)(uintptr_t)server->req_q_buf;
        q_info.req_q_rkey  = mr_req_queue->rkey;
        q_info.resp_q_addr = (uint64_t)(uintptr_t)server->resp_q_buf;
        q_info.resp_q_rkey = mr_resp_queue->rkey;
        q_info.images_in_addr = (uint64_t)(uintptr_t)images_in;
        q_info.images_in_rkey = mr_images_in->rkey;
        q_info.images_out_addr = (uint64_t)(uintptr_t)images_out;
        q_info.images_out_rkey = mr_images_out->rkey;
        q_info.queue_capacity = server->queue_capacity;

        send_over_socket(&q_info, sizeof(q_info));

    }

    ~server_queues_context()
    {
        /* TODO destroy the additional server MRs here */
        ibv_dereg_mr(mr_req_queue);
        ibv_dereg_mr(mr_resp_queue);
    }

    virtual void event_loop() override
    {
        /* TODO simplified version of server_rpc_context::event_loop. As the
         * client use one sided operations, we only need one kind of message to
         * terminate the server at the end. */

        rpc_request* req;
        bool terminate = false, got_last_cqe = false;

        while (!terminate || !got_last_cqe) {
            struct ibv_wc wc;
            
            int ncqes = ibv_poll_cq(cq, 1, &wc);
            if (ncqes < 0) {
                perror("ibv_poll_cq() failed");
                exit(1);
            }

            if (ncqes == 0) 
                continue;

            VERBS_WC_CHECK(wc);

            switch (wc.opcode) {
                case IBV_WC_RECV:
                    req = &requests[wc.wr_id];
                    if (req->request_id == -1) {
                        printf("Terminating...\n");
                        terminate = true;
                        post_rdma_write(req->output_addr, 0, req->output_rkey, 0, 0, wc.wr_id, (uint32_t*)&req->request_id);
                    }
                    break;
                    
                case IBV_WC_RDMA_WRITE:
                    if (terminate)
                        got_last_cqe = true;
                    break;
                    
                default:
                    printf("Unexpected completion\n");
                    assert(false);
            }
        }
    }
};

struct client_scratch {
    int           idx_read;
    int           idx_write;
    request_slot  req_slot;
    response_slot resp_slot;
};

class client_queues_context : public rdma_client_context {
 private:
    /* TODO add necessary context to track the client side of the GPU's
     * producer/consumer queues */
    int req_q_tail;
    int resp_q_head;

    client_scratch client_buf;

    uint64_t req_q_head_addr;
    uint64_t req_q_tail_addr;
    uint64_t req_q_slots_adrr;
    uint32_t req_q_rkey;

    uint64_t resp_q_head_addr;
    uint64_t resp_q_tail_addr;
    uint64_t resp_q_slots_adrr;
    uint32_t resp_q_rkey;

    uint64_t images_in_addr;
    uint32_t images_in_rkey;

    uint64_t images_out_addr;
    uint32_t images_out_rkey;

    uint32_t queue_capacity;
    uint32_t queue_mask;

    struct ibv_mr *mr_images_in; /* Memory region for input images */
    struct ibv_mr *mr_images_out; /* Memory region for output images */
    /* TODO define other memory regions used by the client here */
    struct ibv_mr *mr_client;

    /* Block until one completion is reaped from the CQ (any opcode). */
    void wait_completion()
    {
        struct ibv_wc wc;
        int ncqes;
        do {
            ncqes = ibv_poll_cq(cq, 1, &wc);
            if (ncqes < 0) {
                perror("ibv_poll_cq() failed");
                exit(1);
            }
        } while (ncqes == 0);
        VERBS_WC_CHECK(wc);
    }

    /* RDMA Write posted UNSIGNALED (send_flags = 0): generates no CQE. The caller
     * must ensure a later SIGNALED WR on this QP is completed, so this WQE's send-
     * queue slot is reclaimed (RC completes the SQ strictly in post order). */
    void post_rdma_write_unsignaled(uint64_t remote_dst, uint32_t len, uint32_t rkey,
                                    void *local_src, uint32_t lkey)
    {
        struct ibv_sge sg = { (uint64_t)(uintptr_t)local_src, len, lkey };
        struct ibv_send_wr wr = {}, *bad_wr;

        wr.opcode              = IBV_WR_RDMA_WRITE;
        wr.sg_list             = &sg;
        wr.num_sge             = 1;
        wr.send_flags          = 0;          /* unsignaled: no completion */
        wr.wr.rdma.remote_addr = remote_dst;
        wr.wr.rdma.rkey        = rkey;

        if (ibv_post_send(qp, &wr, &bad_wr)) {
            perror("ibv_post_send() failed");
            exit(1);
        }
    }

 public:
    client_queues_context(uint16_t tcp_port) : rdma_client_context(tcp_port)
    {
        /* TODO communicate with server to discover number of queues, necessary
         * rkeys / address, or other additional information needed to operate
         * the GPU queues remotely. */
        queue_connection_info remote_info;
        
        recv_over_socket(&remote_info, sizeof(remote_info));

        req_q_head_addr  = remote_info.req_q_addr + HEAD_OFFSET;
        req_q_tail_addr  = remote_info.req_q_addr + TAIL_OFFSET;
        req_q_slots_adrr = remote_info.req_q_addr + SLOTS_OFFSET;
        req_q_rkey       = remote_info.req_q_rkey;

        resp_q_head_addr  = remote_info.resp_q_addr + HEAD_OFFSET;
        resp_q_tail_addr  = remote_info.resp_q_addr + TAIL_OFFSET;
        resp_q_slots_adrr = remote_info.resp_q_addr + SLOTS_OFFSET;
        resp_q_rkey       = remote_info.resp_q_rkey;

        images_in_addr  = remote_info.images_in_addr;
        images_in_rkey  = remote_info.images_in_rkey;
        images_out_addr = remote_info.images_out_addr;
        images_out_rkey = remote_info.images_out_rkey;

        queue_capacity = remote_info.queue_capacity;
        queue_mask     = queue_capacity - 1;
    
        req_q_tail  = 0;
        resp_q_head = 0;


        mr_client = ibv_reg_mr(pd, &client_buf, sizeof(client_buf), IBV_ACCESS_LOCAL_WRITE);
        if (!mr_client){
            perror("ibv_reg_mr() failed for client buffer");
            exit(1);
        }
    }

    ~client_queues_context()
    {
	/* TODO terminate the server and release memory regions and other resources */
        struct ibv_sge sg;
        struct ibv_send_wr wr;
        struct ibv_send_wr *bad_wr;

        struct rpc_request *req = &requests[0];
        req->request_id = -1;
        req->input_rkey = 0;
        req->input_addr = 0;
        req->input_length = 0;
        req->output_rkey = 0;
        req->output_addr = 0;
        req->output_length = 0;

        memset(&sg, 0, sizeof(struct ibv_sge));
        sg.addr = (uintptr_t)req;
        sg.length = sizeof(*req);
        sg.lkey = mr_requests->lkey;

        memset(&wr, 0, sizeof(struct ibv_send_wr));
        wr.sg_list = &sg;
        wr.num_sge = 1;
        wr.opcode = IBV_WR_SEND;
        wr.send_flags = IBV_SEND_SIGNALED;

        if (ibv_post_send(qp, &wr, &bad_wr)) {
            perror("ibv_post_send() failed");
            exit(1);
        }

        bool got_send = false, got_reply = false;
        while (!got_send || !got_reply) {
            struct ibv_wc wc;
            int ncqes = ibv_poll_cq(cq, 1, &wc);
            if (ncqes < 0) {
                perror("ibv_poll_cq() failed");
                exit(1);
            }
            if (ncqes == 0)
                continue;
            VERBS_WC_CHECK(wc);
            switch (wc.opcode) {
                case IBV_WC_SEND:
                    got_send = true;
                    break;
                case IBV_WC_RECV_RDMA_WITH_IMM:
                    got_reply = true;
                    break;
                default:
                    printf("Unexpected completion\n");
                    assert(false);
            }
        }

        ibv_dereg_mr(mr_images_in);
        ibv_dereg_mr(mr_images_out);
        ibv_dereg_mr(mr_client);
    }

    virtual void set_input_images(uchar *images_in, size_t bytes) override
    {
        // TODO register memory
        mr_images_in = ibv_reg_mr(pd, images_in, bytes, 0);
        if (!mr_images_in) {
            perror("ibv_reg_mr() failed for input images");
            exit(1);
        }
    }

    virtual void set_output_images(uchar *images_out, size_t bytes) override
    {
        // TODO register memory
        mr_images_out = ibv_reg_mr(pd, images_out, bytes, IBV_ACCESS_LOCAL_WRITE);
        if (!mr_images_out) {
            perror("ibv_reg_mr() failed for output images");
            exit(1);
        }
    }

    virtual bool enqueue(int img_id, uchar *img_in, uchar *img_out) override
    {
        /* TODO use RDMA Write and RDMA Read operations to enqueue the task on
         * a CPU-GPU producer consumer queue running on the server. */

        /* (a) RDMA Read the GPU-owned head to check whether the request queue is full.
         *     tail is client-owned, so we use our local cached copy. */
        post_rdma_read(&client_buf.idx_read, sizeof(int), mr_client->lkey, req_q_head_addr, req_q_rkey, 0);
        wait_completion();

        int head = client_buf.idx_read;
        if (req_q_tail - head >= (int)queue_capacity)
            return false;

        /* Server-side slot index for the image buffers (they hold OUTSTANDING_REQUESTS images). */
        int slot = img_id % OUTSTANDING_REQUESTS;

        /* (b1) RDMA Write the image pixels into the server's images_in buffer.
         *      Posted UNSIGNALED / no wait: img_in is the caller's stable input
         *      buffer (never reused as scratch), so there is no source-reuse
         *      hazard, and the SIGNALED index write (c) we wait on below reclaims
         *      this WQE (RC completes the SQ in post order). */
        post_rdma_write_unsignaled(images_in_addr + (uint64_t)slot * IMG_SZ, IMG_SZ, images_in_rkey, img_in, mr_images_in->lkey);

        /* (b2) RDMA Write the request slot. in_img/out_img are the SERVER-side pixel
         *      addresses so the GPU (via mapped memory) finds the pixels. */
        client_buf.req_slot.img_id  = img_id;
        client_buf.req_slot.in_img  = (uchar *)(uintptr_t)(images_in_addr  + (uint64_t)slot * IMG_SZ);
        client_buf.req_slot.out_img = (uchar *)(uintptr_t)(images_out_addr + (uint64_t)slot * IMG_SZ);

        uint64_t slot_addr = req_q_slots_adrr + (uint64_t)(req_q_tail & queue_mask) * sizeof(request_slot);
        /* Posted UNSIGNALED / no wait. client_buf.req_slot stays valid until the
         * end-of-call wait on (c), which (RC in-order completion) guarantees this
         * write finished at the server before the next enqueue reuses req_slot. */
        post_rdma_write_unsignaled(slot_addr, sizeof(request_slot), req_q_rkey, &client_buf.req_slot, mr_client->lkey);

        /* (c) RDMA Write the incremented producer index (tail), SIGNALED. RC places
         *     writes at the server in post order, so the GPU never sees an advanced
         *     tail pointing at an unwritten slot. Waiting on this one completion
         *     also confirms (b1)/(b2) landed at the server and reclaims their WQEs. */
        req_q_tail++;
        client_buf.idx_write = req_q_tail;
        post_rdma_write(req_q_tail_addr, sizeof(int), req_q_rkey, &client_buf.idx_write, mr_client->lkey, 0);




        //~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~
        struct ibv_sge sgl[3];
        memset(&sg, 0, sizeof(sgl));

        sgl[0] = {(uint64_t)(uintptr_t)img_in, IMG_SZ, mr_images_in->lkey};
        sgl[1] = {(uint64_t)(uintptr_t)&client_buf.req_slot, sizeof(request_slot), mr_client->lkey};
        sgl[2] = {(uint64_t)(uintptr_t)&client_buf.idx_write, sizeof(int), mr_client->lkey};

        struct ibv_send_wr wr[3], *bad_wr;
        memset(&wr, 0, sizeof(wr));

        wr[0].opcode              = IBV_WR_RDMA_WRITE;
        wr[0].sg_list             = &sgl[0];
        wr[0].num_sge             = 1;
        wr[0].send_flags          = 0;          /* unsignaled: no completion */
        wr[0].wr.rdma.remote_addr = images_in_addr + (uint64_t)slot * IMG_SZ;
        wr[0].wr.rdma.rkey        = images_in_rkey;

        wr[1].opcode              = IBV_WR_RDMA_WRITE;
        wr[1].sg_list             = &sgl[1];
        wr[1].num_sge             = 1;
        wr[1].send_flags          = 0;          /* unsignaled: no completion */
        wr[1].wr.rdma.remote_addr = slot_addr;
        wr[1].wr.rdma.rkey        = req_q_rkey;

        wr[2].opcode              = IBV_WR_RDMA_WRITE;
        wr[2].wr_id               = 0;
        wr[2].sg_list             = &sgl[2];
        wr[2].num_sge             = 1;
        wr[2].send_flags          = IBV_SEND_SIGNALED;
        wr[2].wr.rdma.remote_addr = req_q_tail_addr;
        wr[2].wr.rdma.rkey        = req_q_rkey;


        wr[0].next = &wr[1];
        wr[1].next = &wr[2];
        wr[2].next = NULL;

        if (ibv_post_send(qp, &wr[0], &bad_wr)) {
            perror("ibv_post_send() failed");
            exit(1);
        }   

        //~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~


        wait_completion();

        return true;
    }

    virtual bool dequeue(int *img_id) override
    {
        /* TODO use RDMA Write and RDMA Read operations to detect the completion and dequeue a processed image
         * through a CPU-GPU producer consumer queue running on the server. */

        /* (a) RDMA Read the GPU-owned tail (producer index) to check whether the
         *     response queue is empty. head is client-owned, so we use our local
         *     cached copy. We wait for the read to complete, but we do NOT wait for
         *     the GPU to complete any particular task. */
        post_rdma_read(&client_buf.idx_read, sizeof(int), mr_client->lkey, resp_q_tail_addr, resp_q_rkey, 0);
        wait_completion();

        int tail = client_buf.idx_read;
        if (resp_q_head >= tail)
            return false;

        /* (b1) RDMA Read the response slot (contains the completed image id). The
         *      GPU released the tail only after writing this slot, so seeing an
         *      advanced tail guarantees the slot content is already in host memory. */
        uint64_t slot_addr = resp_q_slots_adrr + (uint64_t)(resp_q_head & queue_mask) * sizeof(response_slot);
        post_rdma_read(&client_buf.resp_slot, sizeof(response_slot), mr_client->lkey, slot_addr, resp_q_rkey, 0);
        wait_completion();

        int completed_id = client_buf.resp_slot.img_id;

        /* (b2) RDMA Read the processed image content from the server's output buffer
         *      into the client's local output buffer. The server-side pixels live in
         *      the slot the request was submitted to; the local destination matches
         *      the pointer the caller passed to enqueue for this image id. */
        int server_slot = completed_id % OUTSTANDING_REQUESTS;
        uchar *local_dst = (uchar *)mr_images_out->addr + (uint64_t)((uint64_t)completed_id % N_IMAGES) * IMG_SZ;
        post_rdma_read(local_dst, IMG_SZ, mr_images_out->lkey, images_out_addr + (uint64_t)server_slot * IMG_SZ, images_out_rkey, 0);
        wait_completion();

        /* (c) RDMA Write the incremented consumer index (head), freeing the slot.
         *     Ordering after the content read is guaranteed by the RC QP, so the GPU
         *     never overwrites a slot whose result we have not yet fetched. */
        resp_q_head++;
        client_buf.idx_write = resp_q_head;
        post_rdma_write(resp_q_head_addr, sizeof(int), resp_q_rkey, &client_buf.idx_write, mr_client->lkey, 0);
        wait_completion();

        *img_id = completed_id;
        return true;
    }
};

std::unique_ptr<rdma_server_context> create_server(mode_enum mode, uint16_t tcp_port)
{
    switch (mode) {
    case MODE_RPC_SERVER:
        return std::make_unique<server_rpc_context>(tcp_port);
    case MODE_QUEUE:
        return std::make_unique<server_queues_context>(tcp_port);
    default:
        printf("Unknown mode.\n");
        exit(1);
    }
}

std::unique_ptr<rdma_client_context> create_client(mode_enum mode, uint16_t tcp_port)
{
    switch (mode) {
    case MODE_RPC_SERVER:
        return std::make_unique<client_rpc_context>(tcp_port);
    case MODE_QUEUE:
        return std::make_unique<client_queues_context>(tcp_port);
    default:
        printf("Unknown mode.\n");
        exit(1);
    }
    
}

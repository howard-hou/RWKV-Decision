// Local PyTorch binding for BlinkDL's bf16 clampw kernel.
#include <ATen/ATen.h>
#include <torch/library.h>
#include <c10/cuda/CUDAGuard.h>
#include <c10/cuda/CUDAException.h>
#include <cuda_bf16.h>

using bf = __nv_bfloat16;
void decision_forward(cudaStream_t,int,int,int,bf*,bf*,bf*,bf*,bf*,bf*,bf*,float*,float*);
void decision_backward(cudaStream_t,int,int,int,bf*,bf*,bf*,bf*,bf*,bf*,bf*,float*,float*,
                  bf*,bf*,bf*,bf*,bf*,bf*);

static bf* ptr(const at::Tensor& x) {
    return reinterpret_cast<bf*>(x.data_ptr<at::BFloat16>());
}

// Forward takes [r,w,k,v,a,b]. Backward appends [dy,state,sa].
static std::vector<at::Tensor> run(at::TensorList args) {
    TORCH_CHECK(args.size()==6 || args.size()==9, "Expected 6 or 9 tensors");
    const auto& x = args[0];
    TORCH_CHECK(x.is_cuda() && x.dim()==4 && x.numel()>0 && x.numel()<=INT_MAX,
                "Expected non-empty CUDA [B,T,H,N] with 32-bit indexing");
    const int B=x.size(0), T=x.size(1), H=x.size(2), N=x.size(3);
    TORCH_CHECK(B<=65535 && N==_N_ && T%_CHUNK_LEN_==0 &&
                int64_t(T/_CHUNK_LEN_)*N*N<=INT_MAX, "Invalid WKV shape");
    const c10::cuda::CUDAGuard guard(x.device());
    const auto stream = c10::cuda::getCurrentCUDAStream().stream();
    const std::vector<int64_t> shape{B,H,T/_CHUNK_LEN_,N,N};
    for (size_t i=0; i<args.size(); ++i) {
        const auto& t=args[i];
        TORCH_CHECK(t.device()==x.device() && t.is_contiguous() &&
                    t.scalar_type()==(i<7 ? at::kBFloat16 : at::kFloat) &&
                    t.sizes()==(i==7 ? at::IntArrayRef(shape) : x.sizes()),
                    "Invalid WKV tensor ",i);
    }
    auto p=[&](int i){return ptr(args[i]);};
    if (args.size()==6) {
        auto y=at::empty_like(x);
        auto s=at::empty(shape,x.options().dtype(at::kFloat));
        auto sa=at::empty(x.sizes(),s.options());
        decision_forward(stream,B,T,H,p(0),p(1),p(2),p(3),p(4),p(5),ptr(y),
                    s.data_ptr<float>(),sa.data_ptr<float>());
        C10_CUDA_KERNEL_LAUNCH_CHECK();
        return {y,s,sa};
    }
    std::vector<at::Tensor> g;
    for (int i=0; i<6; ++i) g.push_back(at::empty_like(x));
    decision_backward(stream,B,T,H,p(0),p(1),p(2),p(3),p(4),p(5),p(6),
                 args[7].data_ptr<float>(),args[8].data_ptr<float>(),
                 ptr(g[0]),ptr(g[1]),ptr(g[2]),ptr(g[3]),ptr(g[4]),ptr(g[5]));
    C10_CUDA_KERNEL_LAUNCH_CHECK();
    return g;
}

TORCH_LIBRARY(rwkv_decision_wkv, m) {
    m.def("run(Tensor[] inputs) -> Tensor[]", run);
}

"""Train-step throughput microbenchmark for the arms of protocol v01.

Times forward+backward+AdamW step on random 224x224 tensors (no data loading),
so it measures compute only. Weights are random (timing does not depend on them).
"""
import argparse, json, math, time, platform
import torch, torch.nn as nn, torch.nn.functional as F
import timm


class KernelAttention(nn.Module):
    """Multi-head attention with positive random features (FAVOR+, m features)."""
    def __init__(self, d, heads, m, kernel=True):
        super().__init__()
        self.h, self.dh, self.m, self.kernel = heads, d // heads, m, kernel
        self.qkv = nn.Linear(d, 3 * d)
        self.proj = nn.Linear(d, d)
        self.register_buffer("w", torch.randn(heads, m, self.dh))

    def phi(self, x):  # x: B,h,N,dh
        x = x / self.dh ** 0.25
        wx = torch.einsum("bhnd,hmd->bhnm", x, self.w)
        return torch.exp(wx - (x ** 2).sum(-1, keepdim=True) / 2 - wx.amax(-1, keepdim=True)) / math.sqrt(self.m)

    def forward(self, x):
        B, N, D = x.shape
        q, k, v = self.qkv(x).view(B, N, 3, self.h, self.dh).permute(2, 0, 3, 1, 4)
        if self.kernel:
            qp, kp = self.phi(q), self.phi(k)
            kv = torch.einsum("bhnm,bhnd->bhmd", kp, v)
            z = 1.0 / (torch.einsum("bhnm,bhm->bhn", qp, kp.sum(2)) + 1e-6)
            out = torch.einsum("bhnm,bhmd,bhn->bhnd", qp, kv, z)
        else:
            out = F.scaled_dot_product_attention(q, k, v)
        return self.proj(out.transpose(1, 2).reshape(B, N, D))


class Block(nn.Module):
    def __init__(self, d, heads, m, kernel, sn):
        super().__init__()
        self.n1, self.n2 = nn.LayerNorm(d), nn.LayerNorm(d)
        self.attn = KernelAttention(d, heads, m, kernel)
        self.mlp = nn.Sequential(nn.Linear(d, 4 * d), nn.GELU(), nn.Linear(4 * d, d))
        if sn:
            for mod in [self.attn.qkv, self.attn.proj, self.mlp[0], self.mlp[2]]:
                nn.utils.parametrizations.spectral_norm(mod)

    def forward(self, x):
        x = x + self.attn(self.n1(x))
        return x + self.mlp(self.n2(x))


class Student(nn.Module):
    """d=192, 4 blocks, 3 heads, 8-px patches, RFF-GP head D_L=1024 (proposal r02)."""
    def __init__(self, m=64, kernel=True, sn=True, gp=True, patch=8, n_cls=4):
        super().__init__()
        d = 192
        self.embed = nn.Conv2d(3, d, patch, patch)
        n = (224 // patch) ** 2 + 1
        self.cls = nn.Parameter(torch.zeros(1, 1, d))
        self.pos = nn.Parameter(torch.zeros(1, n, d))
        self.blocks = nn.Sequential(*[Block(d, 3, m, kernel, sn) for _ in range(4)])
        self.norm = nn.LayerNorm(d)
        self.gp = gp
        if gp:
            self.register_buffer("W", torch.randn(1024, d))
            self.register_buffer("b", torch.rand(1024) * 2 * math.pi)
            self.head = nn.Linear(1024, n_cls)
        else:
            self.head = nn.Linear(d, n_cls)

    def forward(self, x):
        x = self.embed(x).flatten(2).transpose(1, 2)
        x = torch.cat([self.cls.expand(x.shape[0], -1, -1), x], 1) + self.pos
        x = self.norm(self.blocks(x))[:, 0]
        if self.gp:
            x = math.sqrt(2 / 1024) * torch.cos(x @ self.W.T + self.b)
        return self.head(x)


def timm_arm(name):
    return lambda: timm.create_model(name, pretrained=False, num_classes=4)


ARMS = {
    "student_kernel_m64_sngp": (lambda: Student(64), 64),
    "student_softmax_attn": (lambda: Student(64, kernel=False, sn=False, gp=False), 64),
    "student_kernel_m16": (lambda: Student(16, sn=False, gp=False), 64),
    "student_kernel_m128": (lambda: Student(128, sn=False, gp=False), 64),
    "deit_tiny": (timm_arm("deit_tiny_patch16_224"), 64),
    "tiny_vit_5m": (timm_arm("tiny_vit_5m_224"), 64),
    "mobilenetv4_conv_small": (timm_arm("mobilenetv4_conv_small"), 64),
    "mobilevit_xs": (timm_arm("mobilevit_xs"), 64),
    "mobilevitv2_050": (timm_arm("mobilevitv2_050"), 64),
    "efficientformerv2_s0": (timm_arm("efficientformerv2_s0"), 64),
    "vit_b16_teacher": (timm_arm("vit_base_patch16_224"), 16),
}


def bench(name, device, steps, warm, distill_teacher=None):
    make, bs = ARMS[name]
    torch.manual_seed(0)
    model = make().to(device).train()
    opt = torch.optim.AdamW(model.parameters(), lr=1e-4, weight_decay=0.05)
    x = torch.randn(bs, 3, 224, 224, device=device)
    y = torch.randint(0, 4, (bs,), device=device)
    params = sum(p.numel() for p in model.parameters())

    def step():
        out = model(x)
        loss = F.cross_entropy(out, y)
        if distill_teacher is not None:
            with torch.no_grad():
                t = distill_teacher(x)
            loss = 0.5 * loss + 0.5 * 16 * F.kl_div(F.log_softmax(out / 4, -1), F.softmax(t / 4, -1), reduction="batchmean")
        opt.zero_grad(set_to_none=True)
        loss.backward()
        opt.step()

    def sync():
        if device != "cpu":
            torch.cuda.synchronize()

    for _ in range(warm):
        step()
    sync()
    t0 = time.perf_counter()
    for _ in range(steps):
        step()
    sync()
    dt = time.perf_counter() - t0
    return {"arm": name + ("+distill" if distill_teacher is not None else ""), "device": device,
            "batch": bs, "params_M": round(params / 1e6, 2), "steps": steps,
            "sec_per_step": round(dt / steps, 4), "img_per_sec": round(bs * steps / dt, 1)}


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--steps", type=int, default=10)
    ap.add_argument("--warm", type=int, default=3)
    ap.add_argument("--arms", default=",".join(ARMS))
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    torch.set_num_threads(torch.get_num_threads())
    rows = []
    for name in a.arms.split(","):
        r = bench(name, a.device, a.steps, a.warm)
        print(json.dumps(r), flush=True)
        rows.append(r)
    if "student_kernel_m64_sngp" in a.arms:
        teacher = timm.create_model("vit_base_patch16_224", pretrained=False, num_classes=4).to(a.device).eval()
        r = bench("student_kernel_m64_sngp", a.device, a.steps, a.warm, distill_teacher=teacher)
        print(json.dumps(r), flush=True)
        rows.append(r)
    meta = {"host": "local", "torch": torch.__version__, "timm": timm.__version__,
            "threads": torch.get_num_threads(),
            "gpu": torch.cuda.get_device_name(0) if a.device != "cpu" else None,
            "cpu": platform.processor(), "measured_at": time.strftime("%Y-%m-%dT%H:%M:%S%z")}
    json.dump({"meta": meta, "rows": rows}, open(a.out, "w"), indent=1)

import torch
import torch.nn.functional as F

from kernels.benchmark import Benchmark

MEAN = [0.48145466, 0.4578275, 0.40821073]
STD = [0.26862954, 0.26130258, 0.27577711]


def random_boxes(n, device):
    xy = torch.rand(n, 2, device=device) * 1024
    wh = torch.rand(n, 2, device=device) * 256 + 1
    return torch.cat([xy, xy + wh], dim=1)


def box_iou(b):
    lt = torch.maximum(b[:, None, :2], b[None, :, :2])
    rb = torch.minimum(b[:, None, 2:], b[None, :, 2:])
    wh = (rb - lt).clamp(min=0)
    inter = wh[..., 0] * wh[..., 1]
    area = (b[:, 2] - b[:, 0]) * (b[:, 3] - b[:, 1])
    return inter / (area[:, None] + area[None, :] - inter)


def nms_ref(boxes, scores, iou_threshold):
    order = torch.sort(scores, stable=True, descending=True).indices
    over = (box_iou(boxes[order]) > iou_threshold).triu(1).float()
    keep = torch.ones(len(order), device=boxes.device)
    while True:
        new = (keep @ over == 0).float()
        if torch.equal(new, keep):
            return order[keep.bool()]
        keep = new


def cc_roots(mask):
    b, _, h, w = mask.shape
    fg = mask.view(b, -1) != 0
    big = float(h * w)
    idx = torch.arange(h * w, device=mask.device, dtype=torch.float32).expand(b, -1)
    lab = torch.where(fg, idx, big)
    while True:
        nb = -F.max_pool2d(-lab.view(b, 1, h, w), 3, 1, 1).view(b, -1)
        new = torch.where(fg, torch.minimum(lab, nb), big)
        new = torch.where(fg, new.gather(1, new.long().clamp(max=h * w - 1)), big)
        if torch.equal(new, lab):
            return fg, lab.long()
        lab = new


class GenericNmsBenchmark(Benchmark):
    seed: int = 42

    def setup(self):
        self.boxes = random_boxes(1000, self.device)
        self.scores = torch.rand(1000, device=self.device)

    def benchmark_base(self):
        self.out = self.kernel.generic_nms(self.boxes, self.scores, 0.5, False)

    def verify_base(self) -> torch.Tensor:
        return nms_ref(self.boxes, self.scores, 0.5)

    def setup_large(self):
        self.boxes = random_boxes(10000, self.device)
        self.scores = torch.rand(10000, device=self.device)

    def benchmark_large(self):
        self.out = self.kernel.generic_nms(self.boxes, self.scores, 0.5, False)

    def verify_large(self) -> torch.Tensor:
        return nms_ref(self.boxes, self.scores, 0.5)


class ConnectedComponentsBenchmark(Benchmark):
    seed: int = 42

    def _reference(self):
        # Equals self.out iff every pixel's kernel label class has the same min-index root as its reference component.
        fg, roots = cc_roots(self.mask)
        b, n = fg.shape
        out = self.out.reshape(b, n).long()
        idx = torch.arange(b * n, device=out.device).view(b, n)
        _, inv = torch.unique(out + (idx // n) * (out.max() + 1), return_inverse=True)
        kroots = torch.full((int(inv.max()) + 1,), b * n, device=out.device).scatter_reduce(0, inv.view(-1), idx.view(-1), "amin")
        kroots = kroots[inv].view(b, n) % n
        ok = (fg == (out != 0)) & (~fg | (kroots == roots))
        return torch.where(ok, out, -1).to(self.out.dtype).view_as(self.out)

    def setup(self):
        self.mask = (torch.rand(4, 1, 512, 512, device=self.device) < 0.45).to(torch.uint8)

    def benchmark_base(self):
        self.out, _ = self.kernel.cc_2d(self.mask, True)

    def verify_base(self) -> torch.Tensor:
        return self._reference()

    def setup_large(self):
        self.mask = (torch.rand(16, 1, 1024, 1024, device=self.device) < 0.45).to(torch.uint8)

    def benchmark_large(self):
        self.out, _ = self.kernel.cc_2d(self.mask, True)

    def verify_large(self) -> torch.Tensor:
        return self._reference()


class ResizeNormalizeBenchmark(Benchmark):
    seed: int = 42

    def _images(self, n, height, width, size):
        self.images = [
            torch.randint(0, 256, (3, height, width), device=self.device, dtype=torch.uint8) for _ in range(n)
        ]
        self.sizes = [size] * n

    def _run(self):
        out = self.kernel.resize_normalize(
            self.images, self.sizes, MEAN, STD, 1 / 255, "bicubic", round_to_uint8=False
        )
        self.out = torch.stack(out)

    def _reference(self):
        x = torch.stack(self.images).float()
        x = F.interpolate(x, size=self.sizes[0], mode="bicubic", antialias=True, align_corners=False)
        mean = torch.tensor(MEAN, device=self.device)[:, None, None]
        std = torch.tensor(STD, device=self.device)[:, None, None]
        return (x / 255 - mean) / std

    def setup(self):
        self._images(8, 480, 640, (224, 224))

    def benchmark_base(self):
        self._run()

    def verify_base(self) -> torch.Tensor:
        return self._reference()

    def setup_large(self):
        self._images(32, 1080, 1920, (384, 384))

    def benchmark_large(self):
        self._run()

    def verify_large(self) -> torch.Tensor:
        return self._reference()

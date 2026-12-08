"""Ordered EVA graph segments, with bounded advance and a complete deferred tail."""
import torch


class SegmentedVision:
    def __init__(self, model, sample, blocks_per_segment=4, stream=None):
        assert not model.fp16_enabled and not model.training
        self.stream = torch.cuda.Stream() if stream is None else stream
        self.input = sample.clone()
        self.shape = sample.shape
        self.graphs, self.boundaries = [], []
        self.limit = None
        self.pending = None
        backbone = model.img_backbone
        pool = torch.cuda.graph_pool_handle()
        self.stream.wait_stream(torch.cuda.current_stream())

        def prefix(img):
            img = img.reshape(-1, *img.shape[-3:])
            if model.use_grid_mask:
                img = model.grid_mask(img)
            x = backbone.patch_embed(img.to(backbone.patch_embed.proj.weight.dtype))
            if backbone.pos_embed is not None:
                get_abs_pos = backbone.forward.__func__.__globals__['get_abs_pos']
                x = x + get_abs_pos(backbone.pos_embed, backbone.pretrain_use_cls_token,
                                    (x.shape[1], x.shape[2])).to(x.dtype)
            return x

        blocks = list(backbone.blocks)
        functions = []
        for start in range(0, len(blocks), blocks_per_segment):
            group = blocks[start:start+blocks_per_segment]
            def segment(x, group=group, first=start==0, last=start+blocks_per_segment>=len(blocks)):
                if first:
                    x = prefix(x)
                for block in group:
                    x = block(x)
                if last:
                    features = [x.permute(0,3,1,2)]
                    if model.with_img_neck:
                        features = model.img_neck(features)
                    x = features[model.position_level]
                    bn,c,h,w = x.shape
                    x = x.view(self.shape[0],bn//self.shape[0],c,h,w)
                return x
            functions.append(segment)
        x = self.input
        for fn in functions:
            with torch.cuda.stream(self.stream):
                for _ in range(2):
                    warm = fn(x)
            self.stream.synchronize()
            del warm
            graph = torch.cuda.CUDAGraph()
            with torch.cuda.graph(graph, pool=pool, stream=self.stream):
                y = fn(x)
            self.graphs.append(graph)
            self.boundaries.append(y)
            x = y
        self.output = x
        self.stream.synchronize()

    def launch(self, sample, consumed=None, early=False):
        assert self.pending is None
        with torch.cuda.stream(self.stream):
            if consumed is not None:
                self.stream.wait_event(consumed)
            begin, end = [torch.cuda.Event(enable_timing=True) for _ in range(2)]
            begin.record()
            self.input.copy_(sample.reshape(self.shape))
            count = min(self.limit, len(self.graphs)) if early and self.limit is not None else len(self.graphs)
            for graph in self.graphs[:count]:
                graph.replay()
            if count < len(self.graphs):
                self.pending = (count, end)
            else:
                end.record()
        return begin, end

    def finish_pending(self):
        if self.pending is None:
            return
        count, end = self.pending
        with torch.cuda.stream(self.stream):
            for graph in self.graphs[count:]:
                graph.replay()
            end.record()
        self.pending = None

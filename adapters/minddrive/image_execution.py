"""Opt-in image preparation candidates for the released evaluation pipeline."""
from concurrent.futures import ThreadPoolExecutor

import numpy as np
from PIL import Image


class ImagePreparationRewrite:
    def __init__(self, transforms):
        self.transforms = transforms
        self.index = next(i for i, t in enumerate(transforms)
                          if type(t).__name__ == 'ResizeCropFlipRotImage')
        self.original = transforms[self.index]
        self.loader = next(t for t in transforms
                           if type(t).__name__ == 'LoadMultiViewImageFromFilesInCeph')
        assert transforms[0] is self.loader and self.loader.to_float32
        assert not self.original.training
        assert self.original.data_aug_conf['rot_lim'] == (0., 0.)
        assert all(type(t).__name__ in ('LoadAnnotations3D', 'VADObjectRangeFilter',
                                       'VADObjectNameFilter') for t in transforms[1:self.index])
        self.pool = None

    def configure(self, *, skip_float32=False, threads=0):
        self.close()
        assert threads in (0, 2, 4, 6)
        self.loader.to_float32 = not skip_float32
        if threads:
            self.pool = ThreadPoolExecutor(max_workers=threads)
            self.transforms[self.index] = self

    def __call__(self, results):
        images = results['img']
        assert len(images) == 6
        assert all(im.dtype in (np.dtype('uint8'), np.dtype('float32')) for im in images)
        resize, resize_dims, crop, flip, rotate = self.original._sample_augmentation()

        def transform(im):
            image, matrix = self.original._img_transform(
                Image.fromarray(np.uint8(im)), resize=resize, resize_dims=resize_dims,
                crop=crop, flip=flip, rotate=rotate)
            return np.array(image).astype(np.float32), matrix

        outputs = list(self.pool.map(transform, images))
        for i, (_, matrix) in enumerate(outputs):
            results['cam_intrinsic'][i][:3, :3] = matrix @ results['cam_intrinsic'][i][:3, :3]
        results['img'] = [image for image, _ in outputs]
        results['lidar2img'] = [results['cam_intrinsic'][i] @ results['lidar2cam'][i]
                               for i in range(len(results['lidar2cam']))]
        return results

    def close(self):
        if self.pool is not None:
            self.pool.shutdown(wait=True)
            self.pool = None
        self.transforms[self.index] = self.original
        self.loader.to_float32 = True

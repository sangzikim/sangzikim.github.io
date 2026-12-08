"""Render a light-grey SMPL mesh (4DHumans / HMR2.0) over the main person in
each profile photo. Keeps the photo's framing so the site crops it the same way.

usage (from the 4D-Humans repo, env 4D-humans):
  CUDA_VISIBLE_DEVICES=0 PYOPENGL_PLATFORM=egl python smpl_overlay.py OUT_DIR IMG [IMG ...]
  e.g. OUT_DIR=assets/img/front_page/mesh with the three front_page photos
"""
import os
import sys
from pathlib import Path

import cv2
import numpy as np
import torch

from hmr2.configs import CACHE_DIR_4DHUMANS
from hmr2.models import download_models, load_hmr2, DEFAULT_CHECKPOINT
from hmr2.utils import recursive_to
from hmr2.datasets.vitdet_dataset import ViTDetDataset
from hmr2.utils.renderer import Renderer, cam_crop_to_full

LIGHT_GREY = (0.84, 0.84, 0.84)
WORK_MAX_SIDE = 2400   # detect / render at this size (originals are up to 5.9k px)
OUT_HEIGHT = 1800      # saved height; the site shows these at <= ~610 px tall


def pick_main_person(boxes, scores, w, h):
    """Largest, most central confident person (the subject, not edge passers-by)."""
    best, best_score = None, -1.0
    cx, cy = w / 2, h / 2
    for b, s in zip(boxes, scores):
        x0, y0, x1, y1 = b
        area = (x1 - x0) * (y1 - y0) / (w * h)
        bx, by = (x0 + x1) / 2, (y0 + y1) / 2
        dist = np.hypot((bx - cx) / w, (by - cy) / h)   # 0 = centred
        score = area * (1.0 - dist) * s
        if score > best_score:
            best, best_score = b, score
    return best


def main():
    out_dir = Path(sys.argv[1]); out_dir.mkdir(parents=True, exist_ok=True)
    imgs = [Path(p) for p in sys.argv[2:]]

    download_models(CACHE_DIR_4DHUMANS)
    model, model_cfg = load_hmr2(DEFAULT_CHECKPOINT)
    device = torch.device('cuda')
    model = model.to(device).eval()

    from detectron2.config import LazyConfig
    import hmr2
    from hmr2.utils.utils_detectron2 import DefaultPredictor_Lazy
    cfg_path = Path(hmr2.__file__).parent / 'configs' / 'cascade_mask_rcnn_vitdet_h_75ep.py'
    det_cfg = LazyConfig.load(str(cfg_path))
    det_cfg.train.init_checkpoint = "https://dl.fbaipublicfiles.com/detectron2/ViTDet/COCO/cascade_mask_rcnn_vitdet_h/f328730692/model_final_f05665.pkl"
    for i in range(3):
        det_cfg.model.roi_heads.box_predictors[i].test_score_thresh = 0.25
    detector = DefaultPredictor_Lazy(det_cfg)

    renderer = Renderer(model_cfg, faces=model.smpl.faces)

    for p in imgs:
        img = cv2.imread(str(p))
        h0, w0 = img.shape[:2]
        s = min(1.0, WORK_MAX_SIDE / max(h0, w0))
        if s < 1.0:
            img = cv2.resize(img, (round(w0 * s), round(h0 * s)), interpolation=cv2.INTER_AREA)
        h, w = img.shape[:2]

        inst = detector(img)['instances']
        keep = (inst.pred_classes == 0) & (inst.scores > 0.5)
        boxes = inst.pred_boxes.tensor[keep].cpu().numpy()
        scores = inst.scores[keep].cpu().numpy()
        if len(boxes) == 0:
            print(f'{p.name}: no person found'); continue
        box = pick_main_person(boxes, scores, w, h)
        print(f'{p.name}: {len(boxes)} people, using box {np.round(box).astype(int).tolist()}')

        ds = ViTDetDataset(model_cfg, img, box[None])
        batch = recursive_to(next(iter(torch.utils.data.DataLoader(ds, batch_size=1))), device)
        with torch.no_grad():
            out = model(batch)
        img_size = batch['img_size'].float()
        focal = model_cfg.EXTRA.FOCAL_LENGTH / model_cfg.MODEL.IMAGE_SIZE * img_size.max()
        cam_t = cam_crop_to_full(out['pred_cam'], batch['box_center'].float(), batch['box_size'].float(),
                                 img_size, focal).detach().cpu().numpy()
        verts = out['pred_vertices'][0].detach().cpu().numpy()

        view = renderer.render_rgba_multiple([verts], cam_t=[cam_t[0]], render_res=img_size[0],
                                             mesh_base_color=LIGHT_GREY, scene_bg_color=(1, 1, 1),
                                             focal_length=focal)
        rgb = img.astype(np.float32)[:, :, ::-1] / 255.0
        a = view[:, :, 3:]
        comp = rgb * (1 - a) + view[:, :, :3] * a
        comp = (np.clip(comp, 0, 1) * 255).astype(np.uint8)[:, :, ::-1]

        th = min(OUT_HEIGHT, h)
        comp = cv2.resize(comp, (round(w * th / h), th), interpolation=cv2.INTER_AREA)
        dst = out_dir / (p.stem + '.jpg')
        cv2.imwrite(str(dst), comp, [cv2.IMWRITE_JPEG_QUALITY, 86])
        print('  ->', dst, comp.shape)


if __name__ == '__main__':
    main()

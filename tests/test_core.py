import tempfile
import unittest
from pathlib import Path

import numpy as np
import cv2
from PIL import Image

from stitcher import ImageStitcher, StitchError


SAMPLE_DIR = Path(r"D:\桌面\新建文件夹 (2)")
ROTATED_SAMPLE_DIR = Path(r"D:\桌面\4\PlainImages")
FOOTER_RING_DIR = Path(r"D:\桌面\20250916-环\5")


class StitcherTests(unittest.TestCase):
    @unittest.skipUnless(ROTATED_SAMPLE_DIR.exists(), "rotated microscope sample is unavailable")
    def test_rotated_curved_sequence_stitches_without_footer_loss(self):
        paths = sorted(ROTATED_SAMPLE_DIR.glob("*.tif"))
        self.assertEqual(len(paths), 16)
        result = ImageStitcher(preview_max_dimension=1000).stitch(
            paths, mode="自动", run_ocr=False, max_neighbor_scale_difference=0.10
        )
        self.assertFalse(result.manual_fallback)
        self.assertTrue(all(item.footer_top_px == item.height_px for item in result.analyses))
        self.assertGreaterEqual(len(result.pair_matches), 15)
        self.assertGreater(result.panorama.shape[0], 3500)
        self.assertGreater(result.panorama.shape[1], 4000)
        for transform in result.transforms:
            np.testing.assert_allclose(
                np.linalg.svd(transform[:2, :2], compute_uv=False), (1.0, 1.0), atol=1e-6
            )

    @unittest.skipUnless(SAMPLE_DIR.exists(), "local SEM sample is unavailable")
    def test_six_image_linear_sample_orders_and_stitches(self):
        paths = sorted(SAMPLE_DIR.glob("*.tif"))
        self.assertEqual(len(paths), 6)
        result = ImageStitcher(preview_max_dimension=900).stitch(paths, mode="线性", run_ocr=False)
        self.assertIn(result.order, ([0, 1, 2, 3, 4, 5], [5, 4, 3, 2, 1, 0]))
        self.assertGreater(result.panorama.shape[1], 9000)
        self.assertGreater(result.panorama.shape[0], 1500)
        self.assertGreaterEqual(len(result.pair_matches), 5)
        for transform in result.transforms:
            np.testing.assert_allclose(
                np.linalg.svd(transform[:2, :2], compute_uv=False), (1.0, 1.0), atol=1e-6
            )
        refined, stats = ImageStitcher(preview_max_dimension=900).refine_pair_local(
            result,
            fixed_index=0,
            moving_index=1,
            next_index=2,
            options={
                "allow_rigid": True,
                "allow_uniform_scale": True,
                "allow_nonuniform": False,
                "allow_perspective": False,
                "scale_limit_percent": 10,
                "perspective_limit_percent": 5,
            },
        )
        self.assertEqual(refined.shape, result.working_images[1].shape)
        self.assertLessEqual(abs(stats["scale_x"] - 1.0), 0.10 + 1e-6)
        self.assertLessEqual(abs(stats["scale_y"] - 1.0), 0.10 + 1e-6)
        moving = result.working_images[1]
        height, width = moving.shape[:2]
        next_overlap = cv2.warpPerspective(
            np.full(result.working_images[2].shape[:2], 255, dtype=np.uint8),
            np.linalg.inv(result.transforms[1]) @ result.transforms[2],
            (width, height),
            flags=cv2.INTER_NEAREST,
        ) > 0
        self.assertTrue(np.any(next_overlap))
        np.testing.assert_array_equal(refined[next_overlap], moving[next_overlap])

    def test_imports_and_single_image_roundtrip(self):
        with tempfile.TemporaryDirectory() as directory:
            source = Path(directory) / "single.tif"
            Image.fromarray(np.arange(120 * 160, dtype=np.uint8).reshape(120, 160)).save(source)
            result = ImageStitcher().stitch([source], run_ocr=False)
            self.assertEqual(result.panorama.shape[1], 160)
            self.assertEqual(int(result.mask.max()), 255)

    def test_failed_automatic_match_returns_visible_manual_workspace(self):
        with tempfile.TemporaryDirectory() as directory:
            paths = []
            for index, seed in enumerate((12, 987), 1):
                rng = np.random.default_rng(seed)
                source = Path(directory) / f"unrelated-{index}.png"
                Image.fromarray(rng.integers(0, 256, (600, 800), dtype=np.uint8)).save(source)
                paths.append(source)
            result = ImageStitcher(preview_max_dimension=700).stitch(
                paths, run_ocr=False, max_neighbor_scale_difference=0.10
            )
            self.assertTrue(result.manual_fallback)
            self.assertEqual(len(result.working_images), 2)
            self.assertGreater(result.panorama.shape[1], 800)
            self.assertTrue(np.any(result.mask))

    def test_confirmed_uniform_footer_is_applied_before_any_analysis_or_matching(self):
        with tempfile.TemporaryDirectory() as directory:
            paths = []
            heights = (620, 680)
            for index, height in enumerate(heights):
                rng = np.random.default_rng(100 + index)
                image = rng.integers(0, 256, (height, 800), dtype=np.uint8)
                image[-120:] = 12
                source = Path(directory) / f"footer-{index}.png"
                Image.fromarray(image).save(source)
                paths.append(source)
            overrides = {
                str(path).replace("\\", "/"): {
                    "uniform_confirmed": True,
                    "footer_top_px": height - 120,
                    "scale_value": 2.0,
                    "scale_unit": "μm",
                    "scale_bar_px": 200.0,
                }
                for path, height in zip(paths, heights)
            }
            stitcher = ImageStitcher(preview_max_dimension=700)

            def unexpected_analysis(*_args, **_kwargs):
                raise AssertionError("confirmed projects must not analyze every footer again")

            stitcher.analyzer.analyze = unexpected_analysis
            result = stitcher.stitch(paths, run_ocr=True, analysis_overrides=overrides)
            self.assertEqual([item.footer_top_px for item in result.analyses], [500, 560])
            self.assertEqual([image.shape[0] for image in result.working_images], [500, 560])
            self.assertTrue(all(item.status == "统一裁剪已确认" for item in result.analyses))

    def test_partial_confirmed_crop_is_rejected_instead_of_using_full_image(self):
        with tempfile.TemporaryDirectory() as directory:
            paths = []
            for index in range(2):
                source = Path(directory) / f"image-{index}.png"
                Image.fromarray(np.full((160, 240), 100 + index, dtype=np.uint8)).save(source)
                paths.append(source)
            overrides = {
                str(paths[0]).replace("\\", "/"): {
                    "uniform_confirmed": True,
                    "footer_top_px": 120,
                }
            }
            with self.assertRaisesRegex(StitchError, "image-1.png"):
                ImageStitcher().stitch(paths, run_ocr=False, analysis_overrides=overrides)

    @unittest.skipUnless(FOOTER_RING_DIR.exists(), "footer ring sample is unavailable")
    def test_confirmed_crop_removes_footer_before_matching_real_ring(self):
        paths = [FOOTER_RING_DIR / f"1-{number:03d}.tif" for number in range(33, 64, 2)]
        self.assertTrue(all(path.exists() for path in paths))
        overrides = {
            str(path).replace("\\", "/"): {
                "uniform_confirmed": True,
                "footer_top_px": 707,
                "scale_value": 500.0,
                "scale_unit": "μm",
                "scale_bar_px": 0.0,
            }
            for path in paths
        }
        result = ImageStitcher(preview_max_dimension=1000).stitch(
            paths,
            mode="曲线",
            closure_mode="自动判断闭合",
            run_ocr=True,
            analysis_overrides=overrides,
        )
        self.assertFalse(result.manual_fallback)
        self.assertEqual(len(result.pair_matches), 16)
        self.assertTrue(all(image.shape[:2] == (707, 1024) for image in result.working_images))
        self.assertTrue(all(item.footer_top_px == 707 for item in result.analyses))


if __name__ == "__main__":
    unittest.main()

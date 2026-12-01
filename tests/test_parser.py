from __future__ import annotations

import os
import tempfile
import unittest

from ff_cvter.frontend.clang_parser import UnsupportedConstructError, parse_project

ROOT = os.path.dirname(os.path.dirname(os.path.realpath(__file__)))
AUDIO_DIR = os.path.join(ROOT, "examples", "audio_chain")


class TestClangParser(unittest.TestCase):
    def test_parse_multifile_audio_chain(self) -> None:
        srcs = [
            os.path.join(AUDIO_DIR, "fir_filter.c"),
            os.path.join(AUDIO_DIR, "biquad_eq.c"),
            os.path.join(AUDIO_DIR, "gain_mix.c"),
            os.path.join(AUDIO_DIR, "audio_pipeline.c"),
        ]
        proj = parse_project(srcs, include_dirs=[AUDIO_DIR])
        self.assertIn("FirFilter", proj.structs)
        self.assertIn("BiquadState", proj.structs)
        self.assertIn("AudioPipeline", proj.structs)

        # Verify multi-file call graph
        self.assertIn("fir_process_block", proj.call_graph["audio_pipeline_process"])
        self.assertIn("biquad_process_block", proj.call_graph["audio_pipeline_process"])
        self.assertIn("gain_scale", proj.call_graph["audio_pipeline_process"])
        self.assertIn("audio_mix_axpy", proj.call_graph["audio_pipeline_process"])
        self.assertIn("audio_soft_limit", proj.call_graph["audio_pipeline_process"])
        self.assertIn("audio_compute_rms_db", proj.call_graph["audio_pipeline_process"])

    def test_reject_unsupported_goto_and_malloc(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            bad_goto = os.path.join(tmp, "bad_goto.c")
            with open(bad_goto, "w", encoding="utf-8") as f:
                f.write("void f(void) { goto end; end: return; }\n")
            with self.assertRaises(UnsupportedConstructError):
                parse_project([bad_goto])

            bad_malloc = os.path.join(tmp, "bad_malloc.c")
            with open(bad_malloc, "w", encoding="utf-8") as f:
                f.write("#include <stdlib.h>\nvoid f(void) { void *p = malloc(16); free(p); }\n")
            with self.assertRaises(UnsupportedConstructError):
                parse_project([bad_malloc])


if __name__ == "__main__":
    unittest.main()

"""Tests for saved-output checks in the pipeline runner."""

from pathlib import Path

from run_all import PipelineStep, should_skip


def test_pipeline_step_is_skipped_when_all_outputs_exist(tmp_path: Path) -> None:
    step = PipelineStep("example", "src.example", ("a.csv", "nested/b.parquet"))
    (tmp_path / "a.csv").touch()
    (tmp_path / "nested").mkdir()
    (tmp_path / "nested" / "b.parquet").touch()

    assert should_skip(step, project_root=tmp_path)


def test_missing_output_or_force_prevents_skipping(tmp_path: Path) -> None:
    step = PipelineStep("example", "src.example", ("a.csv", "b.parquet"))
    (tmp_path / "a.csv").touch()

    assert not should_skip(step, project_root=tmp_path)
    assert not should_skip(step, force=True, project_root=tmp_path)

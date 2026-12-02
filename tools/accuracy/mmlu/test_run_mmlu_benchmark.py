import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

import pandas as pd

import run_mmlu_benchmark


class LoadTokenizerIfNeededTests(unittest.TestCase):
    @patch.object(run_mmlu_benchmark, "download_tokenizer")
    def test_raw_prompt_format_does_not_load_tokenizer(self, download_tokenizer):
        result = run_mmlu_benchmark._load_tokenizer_if_needed({}, "raw")

        self.assertEqual(result, (None, None))
        download_tokenizer.assert_not_called()

    @patch.object(run_mmlu_benchmark, "download_tokenizer")
    def test_app_prompt_format_does_not_load_tokenizer(self, download_tokenizer):
        result = run_mmlu_benchmark._load_tokenizer_if_needed({}, "app")

        self.assertEqual(result, (None, None))
        download_tokenizer.assert_not_called()

    @patch.object(run_mmlu_benchmark, "download_tokenizer")
    def test_missing_prompt_format_defaults_to_raw(self, download_tokenizer):
        result = run_mmlu_benchmark._load_tokenizer_if_needed({}, None)

        self.assertEqual(result, (None, None))
        download_tokenizer.assert_not_called()

    @patch.object(run_mmlu_benchmark, "download_tokenizer")
    def test_auto_prompt_format_loads_tokenizer(self, download_tokenizer):
        expected = (object(), object())
        run_config = {"Scenarios": []}
        base_context = {"RunConfigPath": "run-config.json"}
        download_tokenizer.return_value = expected

        result = run_mmlu_benchmark._load_tokenizer_if_needed(
            run_config, "auto", base_dir_context=base_context
        )

        self.assertEqual(result, expected)
        download_tokenizer.assert_called_once_with(
            run_config, base_dir_context=base_context
        )

    @patch.object(run_mmlu_benchmark, "save_input_files_and_answers")
    @patch.object(run_mmlu_benchmark, "format_chat_prompts")
    @patch.object(run_mmlu_benchmark, "download_tokenizer")
    def test_auto_input_generation_uses_explicit_base_context(
        self, download_tokenizer, format_chat_prompts, save_inputs
    ):
        tokenizer = object()
        download_tokenizer.return_value = (tokenizer, object())
        format_chat_prompts.side_effect = lambda _, prompts, **__: prompts
        save_inputs.return_value = ["input.json"]
        base_context = {"RunConfigPath": "run-config.json"}

        with TemporaryDirectory() as temp_dir:
            data_dir = Path(temp_dir) / "data"
            (data_dir / "test").mkdir(parents=True)
            (data_dir / "dev").mkdir()
            pd.DataFrame([["Question?", "A1", "B1", "C1", "D1", "A"]]).to_csv(
                data_dir / "test" / "subject_test.csv", header=False, index=False
            )
            pd.DataFrame([["Example?", "A2", "B2", "C2", "D2", "B"]]).to_csv(
                data_dir / "dev" / "subject_dev.csv", header=False, index=False
            )

            result = run_mmlu_benchmark.generate_mmlu_input_files(
                temp_dir,
                {"model_config": {"search": {}}},
                {"Scenarios": [{"Name": "model"}]},
                str(data_dir),
                None,
                None,
                1,
                prompt_format="auto",
                base_dir_context=base_context,
            )

        self.assertEqual(result, ["input.json"])
        download_tokenizer.assert_called_once_with(
            {"Scenarios": [{"Name": "model"}]},
            base_dir_context=base_context,
        )


class WriteMMLUSplitTests(unittest.TestCase):
    def test_converts_hugging_face_rows_to_legacy_subject_csv(self):
        data = pd.DataFrame(
            [
                {
                    "question": "Question one?",
                    "subject": "test_subject",
                    "choices": ["one", "two", "three", "four"],
                    "answer": 2,
                },
                {
                    "question": "Question two?",
                    "subject": "test_subject",
                    "choices": ["alpha", "beta", "gamma", "delta"],
                    "answer": 0,
                },
            ]
        )

        with TemporaryDirectory() as temp_dir:
            parquet_path = Path(temp_dir) / "test.parquet"
            data.to_parquet(parquet_path)

            run_mmlu_benchmark._write_mmlu_split(
                str(parquet_path), temp_dir, "test"
            )

            output = pd.read_csv(
                Path(temp_dir) / "test" / "test_subject_test.csv", header=None
            )

        self.assertEqual(output.iloc[0].tolist(), [
            "Question one?", "one", "two", "three", "four", "C"
        ])
        self.assertEqual(output.iloc[1].tolist(), [
            "Question two?", "alpha", "beta", "gamma", "delta", "A"
        ])


class DownloadMMLUTestDataTests(unittest.TestCase):
    @patch.object(run_mmlu_benchmark, "_write_mmlu_split")
    @patch.object(run_mmlu_benchmark, "hf_hub_download")
    def test_downloads_pinned_dataset_revision(self, hf_hub_download, write_split):
        hf_hub_download.side_effect = ["test.parquet", "dev.parquet"]

        with TemporaryDirectory() as temp_dir:
            with patch.object(run_mmlu_benchmark.shutil, "move"):
                run_mmlu_benchmark.download_mmlu_test_data(temp_dir)

        self.assertEqual(hf_hub_download.call_count, 2)
        for call in hf_hub_download.call_args_list:
            self.assertEqual(
                call.kwargs["revision"],
                run_mmlu_benchmark.MMLU_DATASET_REVISION,
            )


if __name__ == "__main__":
    unittest.main()

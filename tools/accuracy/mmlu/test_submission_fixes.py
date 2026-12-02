import json
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

import pandas as pd
import run_mmlu_benchmark as mmlu


class VerbalPromptTests(unittest.TestCase):
    def setUp(self):
        self.df = pd.DataFrame([['Question?', 'one', 'two', 'three', 'four', 'B']],
                               columns=['question', 'A', 'B', 'C', 'D', 'answer'])

    def test_verbal_final_instruction(self):
        text = mmlu.format_prompt(self.df, 0, include_answer=False, verbal_style=True)
        self.assertTrue(text.endswith(mmlu.VERBAL_ANSWER_INSTRUCTION))
        self.assertIn('D) four', text)

    def test_few_shot_unchanged(self):
        text = mmlu.format_prompt(self.df, 0, verbal_style=True)
        self.assertTrue(text.endswith('\nThe correct answer is B.\n\n'))
        self.assertNotIn(mmlu.VERBAL_ANSWER_INSTRUCTION, text)

    def test_single_token_protocol_unchanged(self):
        self.assertTrue(mmlu.format_prompt(self.df, 0, include_answer=False).endswith('\nAnswer:\n'))
        self.assertTrue(mmlu.format_prompt(self.df, 0).endswith('\nAnswer:\nB\n\n'))


class TinyBatchTests(unittest.TestCase):
    def generate(self, folder, batch=None, verbal=True):
        data = pd.DataFrame([
            dict(subject='math', input_formatted='Example\nAnswer: B\nQuestion1\nAnswer:', answer=0),
            dict(subject='law', input_formatted='Question2\nAnswer:', answer=1),
            dict(subject='math', input_formatted='Question3\nAnswer:', answer=2),
        ])
        config = dict(Subjects=None, DataSplitStep=100, VerbalAnswerFormat=verbal)
        if batch is not None:
            config['TinyMMLUQuestionsPerJob'] = batch
        with patch.object(mmlu, 'hf_hub_download', return_value='unused'), \
             patch.object(mmlu.pd, 'read_parquet', return_value=data):
            return mmlu.generate_tinymmlu_input_config_files(
                folder, config, {'model_config': {'search': {}}}, {}, prompt_format='app')

    def test_batch_coverage_and_subject_identity(self):
        with TemporaryDirectory() as folder:
            paths = self.generate(folder, batch=2)
            self.assertEqual(len(paths), 2)
            answers = [json.loads((Path(p).parent/'answers.json').read_text()) for p in paths]
            self.assertEqual([a for row in answers for a in row['answers']], ['A', 'C', 'B'])
            self.assertEqual([s for row in answers for s in row['subjects']], ['math', 'math', 'law'])
            inputs = [json.loads(Path(p).read_text()) for p in paths]
            for inp in inputs:
                self.assertNotIn('enable_thinking', inp)
                self.assertTrue(all(p['user'].endswith(mmlu.VERBAL_ANSWER_INSTRUCTION) for p in inp['prompts']))
            self.assertIn('Example\nAnswer: B', inputs[0]['prompts'][0]['user'])

    def test_default_retains_subject_jobs_and_raw_prompts(self):
        with TemporaryDirectory() as folder:
            paths = self.generate(folder, verbal=False)
            self.assertEqual(len(paths), 2)
            inp = json.loads(Path(paths[0]).read_text())
            self.assertTrue(inp['prompts'][0]['user'].endswith('Answer:'))
            self.assertEqual(inp['model_config']['search']['max_length'], 1)

    def test_invalid_batch_sizes(self):
        for size in (0, -1, True, 1.5):
            with self.subTest(size=size), TemporaryDirectory() as folder:
                with self.assertRaises(ValueError):
                    self.generate(folder, batch=size)


class ReportingTests(unittest.TestCase):
    def report(self, folder, result_model='target', executor='txt2txt', subjects=None):
        root = Path(folder)
        config = {'Scenarios': [{'Name': 'friendly-model-name',
            'Models': [{'ModelName': 'target'}], 'ExecutionProviders': [{'Name': 'llama-cpp'}]}]}
        result = {'Scenario Name': executor, 'Execution Provider Name': 'llama-cpp',
                  'Model Name': result_model, 'Benchmark Success': True, 'Output': ['A', 'D']}
        answers = {'answers': ['A', 'B'], 'subject': 'mixed', 'subjects': subjects or ['math', 'law']}
        for name, value in [('mlperf_config.json', config), ('results.json', result), ('answers.json', answers)]:
            (root/name).write_text(json.dumps(value), encoding='utf-8')
        mmlu.postprocess({'OutputDir': folder}, [str(root/'results.json')], 1.0, 0)
        return json.loads((root/'report.json').read_text())['Scenarios'][0]['Models'][0]['ScoreMMLU']

    def test_executor_alias_and_subject_scores(self):
        with TemporaryDirectory() as folder:
            score = self.report(folder)[0]
            self.assertEqual(score['Total'], 50)
            self.assertEqual(score['PerSubject'], {'math': 100, 'law': 0})

    def test_unrelated_model_not_matched(self):
        with TemporaryDirectory() as folder:
            self.assertEqual(self.report(folder, result_model='other'), [])

    def test_subject_length_mismatch_rejected(self):
        with TemporaryDirectory() as folder:
            with self.assertRaises(ValueError):
                self.report(folder, subjects=['math'])


if __name__ == '__main__':
    unittest.main()

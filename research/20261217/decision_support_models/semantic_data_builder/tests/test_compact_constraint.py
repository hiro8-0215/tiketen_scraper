import sys
import unittest
from pathlib import Path
from types import SimpleNamespace

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from compact_constraint import CompactConstraint
from schema import parse_response, CODE_FIELDS


class Tokenizer:
    eos_token_id = 100
    def __call__(self, text, **kwargs):
        return SimpleNamespace(input_ids=[ord(text)-40])


class CompactConstraintTest(unittest.TestCase):
    def test_all_categories_have_their_own_range(self):
        grammar = CompactConstraint(Tokenizer(), 2)
        prefix = [0, 0]
        for i, (_, choices) in enumerate(CODE_FIELDS[:7]):
            self.assertEqual(grammar(0, prefix), [grammar.tokens[str(x)] for x in range(len(choices))])
            prefix.append(grammar.tokens['0'])
            self.assertEqual(grammar(0, prefix), [grammar.tokens[',']])
            prefix.append(grammar.tokens[','])

    def test_closed_nine_field_response_and_flags_are_deterministic(self):
        grammar = CompactConstraint(Tokenizer(), 1)
        prefix = [0]
        wanted = [1, 2, 1, 5, 3, 3, 2, 1, 1]
        for step in range(18):
            allowed = grammar(0, prefix)
            token = grammar.tokens[str(wanted[step//2])] if step%2 == 0 else grammar.tokens[']' if step == 17 else ',']
            self.assertIn(token, allowed)
            if step in [14, 16]:
                self.assertEqual(allowed, [token])
            prefix.append(token)
        self.assertEqual(grammar(0, prefix), [100])
        value = parse_response('[1,2,1,5,3,3,2,1,1]')
        self.assertEqual(value['semantic_is_fc_early'], 1)
        self.assertEqual(value['semantic_is_random'], 1)

    def test_multitoken_symbol_refuses_to_guess(self):
        class BadTokenizer(Tokenizer):
            def __call__(self, text, **kwargs):
                return SimpleNamespace(input_ids=[1, 2])
        with self.assertRaisesRegex(ValueError, 'single-token'):
            CompactConstraint(BadTokenizer(), 2)

    def test_batch_rows_derive_independent_flags(self):
        grammar = CompactConstraint(Tokenizer(), 1)
        def prefix(winning):
            codes = [0, 0, winning, 0, 0, 0, 0]
            values = [0]
            for x in codes:
                values.extend([grammar.tokens[str(x)], grammar.tokens[',']])
            return values
        self.assertEqual(grammar(0, prefix(0)), [grammar.tokens['0']])
        self.assertEqual(grammar(1, prefix(1)), [grammar.tokens['1']])

    def test_installed_transformers_accepts_the_retry_grammar(self):
        # Tiny random CPU model is a generation-interface test only. No Qwen
        # loading, CUDA, optimization, training, or persisted feature writes.
        import torch
        from transformers import GPT2Config, GPT2LMHeadModel
        tokenizer = Tokenizer()
        grammar = CompactConstraint(tokenizer, 2)
        model = GPT2LMHeadModel(GPT2Config(vocab_size=128, n_positions=32,
            n_embd=8, n_layer=1, n_head=1, eos_token_id=100, pad_token_id=100))
        model.eval()
        with torch.inference_mode():
            output = model.generate(input_ids=torch.tensor([[1, 2], [2, 3]]),
                max_new_tokens=18, do_sample=False, prefix_allowed_tokens_fn=grammar,
                pad_token_id=100, eos_token_id=100)
        for tokens in output[:, 2:].tolist():
            answer = '[' + ''.join(chr(token+40) for token in tokens)
            parsed = parse_response(answer)
            self.assertNotEqual(parsed['semantic_source'], 'parse_error')

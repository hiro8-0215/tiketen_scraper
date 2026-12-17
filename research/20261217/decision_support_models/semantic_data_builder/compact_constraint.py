"""Token grammar for failed-response retries, not guesses about ticket meaning."""
from schema import CODE_FIELDS


class CompactConstraint:
    def __init__(self, tokenizer, start_length):
        self.start_length = start_length
        self.tokens = {}
        for value in ['0', '1', '2', '3', '4', '5', ',', ']']:
            ids = tokenizer(value, add_special_tokens=False).input_ids
            if len(ids) != 1:
                raise ValueError('Compact retry grammar requires single-token symbols: ' + value)
            self.tokens[value] = ids[0]
        if len(set(self.tokens.values())) != len(self.tokens):
            raise ValueError('Compact retry grammar has ambiguous symbol tokens')
        self.eos = tokenizer.eos_token_id

    def __call__(self, batch_id, input_ids):
        generated = input_ids[self.start_length:]
        step = len(generated)
        if step >= 18:
            return [self.eos]
        if step == 17:
            return [self.tokens[']']]
        if step % 2:
            return [self.tokens[',']]
        field = step // 2
        # The final flags are explicitly defined by W and D in the prompt.
        # Derive them, rather than inventing a missing categorical value.
        if field == 7:
            return [self.tokens['1' if int(generated[4]) == self.tokens['1'] else '0']]
        if field == 8:
            return [self.tokens['1' if int(generated[10]) == self.tokens['3'] else '0']]
        return [self.tokens[str(i)] for i in range(len(CODE_FIELDS[field][1]))]

"""TrOCR decoding for page crops with a bounded retry on the token limit."""


def decode_page_lines(model, processor, pixels, params):
    def generate(images, settings):
        return model.generate(images, **settings, num_return_sequences=1, return_dict_in_generate=False)

    sequences = generate(pixels, params)
    texts = [text.strip() for text in processor.batch_decode(sequences, skip_special_tokens=True)]
    results = [(text, params) for text in texts]
    limit = params['max_new_tokens']
    # The sequence includes a decoder start token. Trailing batch padding
    # doesn't count, but EOS at the last step can be forced by generation.
    position_limit = model.config.decoder.max_position_embeddings - 1
    retry_limit = min(limit * 2, 256, position_limit)
    if retry_limit <= limit or sequences.shape[1] <= limit:
        return results

    pad = model.generation_config.pad_token_id
    retry_params = {**params, 'max_new_tokens': retry_limit}
    for i, sequence in enumerate(sequences):
        generated_length = sum(token != pad for token in sequence.tolist()[1:])
        if generated_length >= limit:
            retry = generate(pixels[i:i + 1], retry_params)
            (text,) = processor.batch_decode(retry, skip_special_tokens=True)
            if text.strip():
                results[i] = (text.strip(), retry_params)
    return results

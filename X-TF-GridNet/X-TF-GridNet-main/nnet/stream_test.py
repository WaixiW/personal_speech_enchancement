import torch

from pTFGridNet import pTFGridNet, StreamingpTFGridNet


def run_test():
    device = torch.device('cpu')

    # Small model for quick testing
    kwargs = dict(n_fft=256,
                  n_layers=2,
                  lstm_hidden_units=32,
                  attn_n_head=2,
                  attn_approx_qk_dim=64,
                  emb_dim=8,
                  emb_ks=3,
                  emb_hs=1,
                  num_spks=10)

    non_stream = pTFGridNet(**kwargs).to(device)
    stream = StreamingpTFGridNet(**kwargs).to(device)

    # Create a synthetic checkpoint from non-streaming model
    sd = non_stream.state_dict()
    print('Non-streaming state_dict keys:', len(sd))

    # Load into streaming model using the adapter
    res = stream.load_non_streaming_checkpoint(sd)
    print('Loaded checkpoint. missing_keys:', res.missing_keys)
    print('Loaded checkpoint. unexpected_keys:', res.unexpected_keys)

    # Prepare a full auxiliary tensor and init streaming caches with precomputed aux embedding
    T_total = T_chunk * 3
    aux_full = torch.randn(B, 2, T_total, F, device=device)
    aux_lengths_full = torch.tensor([T_total] * B, dtype=torch.int, device=device)
    stream.init_streaming(max_cache_len=50, aux=aux_full, aux_lengths=aux_lengths_full)

    B = 1
    T_chunk = 20
    n_fft = kwargs['n_fft']
    F = n_fft // 2 + 1

    for i in range(3):
        mix = torch.randn(B, 2, T_chunk, F, device=device)
        # aux can be None because we precomputed and cached speaker embedding
        esti, spk = stream.step(mix, None, None)
        print(f'Chunk {i}: esti.shape={esti.shape}, spk.shape={spk.shape}')

        # Print brief cache summary
        for li, c in enumerate(stream.layer_caches):
            if c is None:
                print(f'  layer {li}: cache=None')
                continue
            ks = c.get('attn_Ks', None)
            vs = c.get('attn_Vs', None)
            ih = c.get('intra_h', None)
            ih_len = None
            if isinstance(ih, tuple) and ih[0] is not None:
                ih_len = ih[0].shape
            print(f'  layer {li}: attn_heads={len(ks) if ks is not None else 0}, intra_h={ih_len}')


if __name__ == '__main__':
    run_test()

#!/usr/bin/env python3
"""
Test script to verify USEF-TSE with CrossNet backbone integration.
"""

import torch
import sys
import os

# Add the current directory to Python path
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

def test_crossnet_model():
    """Test the CrossNet integration in USEF-TSE."""
    print("Testing USEF-TSE with CrossNet backbone...")
    
    try:
        # Try to import the new model
        from models.model_USEF_CrossNet import Tar_Model
        print("✓ Successfully imported Tar_Model with CrossNet backbone")
    except ImportError as e:
        print(f"✗ Failed to import Tar_Model: {e}")
        return False
    
    try:
        # Import the required components
        from utils.feature import STFT, iSTFT
        from models.local.TFgridnet import TF_gridnet_attentionblock
        
        print("✓ Successfully imported dependencies")
    except ImportError as e:
        print(f"✗ Failed to import dependencies: {e}")
        return False
    
    # Create dummy configuration (matching config-USEF-CrossNet.yaml)
    batch_size = 1
    num_frames = 500  # ~4 seconds at 8000 Hz with hop=64
    n_freqs = 65      # n_fft=128 gives 65 frequency bins
    
    # Create STFT/iSTFT modules
    stft = STFT(n_fft=128, hop_length=64, win_length=128)
    istft = iSTFT(n_fft=128, hop_length=64, win_length=128)
    
    # Create attention module
    real_att = TF_gridnet_attentionblock(
        emb_dim=128,
        n_freqs=n_freqs,
        n_head=4,
        approx_qk_dim=512
    )
    
    # Create the model with CrossNet backbone
    model = Tar_Model(
        stft=stft,
        istft=istft,
        real_att=real_att,
        n_freqs=n_freqs,
        hidden_channels=256,
        n_head=4,
        emb_dim=128,
        emb_ks=1,
        emb_hs=1,
        num_layers=6,
        crossnet_dim_hidden=192,
        crossnet_dim_ffn=384,
        crossnet_dim_squeeze=16,
        crossnet_num_heads=4,
        crossnet_dropout=(0, 0, 0),
        crossnet_kernel_size=(5, 3),
        crossnet_conv_groups=(8, 8),
        crossnet_norms=("LN", "LN", "GN", "LN", "LN", "LN"),
        crossnet_full_share=0,
        crossnet_positional_encoding=True,
        crossnet_positional_encoding_type="random_chunk",
    )
    
    print("✓ Successfully created model with CrossNet backbone")
    
    # Count parameters
    total_params = sum(p.numel() for p in model.parameters())
    trainable_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    print(f"  Total parameters: {total_params:,}")
    print(f"  Trainable parameters: {trainable_params:,}")
    
    # Create dummy input
    input_audio = torch.randn(batch_size, num_frames)
    aux_audio = torch.randn(batch_size, num_frames)
    
    print(f"\nInput shape: {input_audio.shape}")
    print(f"Auxiliary shape: {aux_audio.shape}")
    
    # Test forward pass
    try:
        with torch.no_grad():
            output = model(input_audio, aux_audio)
        
        print(f"✓ Forward pass successful")
        print(f"  Output shape: {output.shape}")
        
        # Check that output shape matches input shape
        if output.shape == input_audio.shape:
            print("✓ Output shape matches input shape")
        else:
            print(f"✗ Output shape mismatch: {output.shape} != {input_audio.shape}")
            return False
            
    except Exception as e:
        print(f"✗ Forward pass failed: {e}")
        import traceback
        traceback.print_exc()
        return False
    
    # Test model in training mode
    try:
        model.train()
        output_train = model(input_audio, aux_audio)
        print("✓ Model works in training mode")
    except Exception as e:
        print(f"✗ Model failed in training mode: {e}")
        return False
    
    # Test model in eval mode
    try:
        model.eval()
        output_eval = model(input_audio, aux_audio)
        print("✓ Model works in evaluation mode")
    except Exception as e:
        print(f"✗ Model failed in evaluation mode: {e}")
        return False
    
    print("\n" + "="*60)
    print("SUCCESS: USEF-TSE with CrossNet backbone integration test passed!")
    print("="*60)
    
    return True

if __name__ == "__main__":
    success = test_crossnet_model()
    sys.exit(0 if success else 1)

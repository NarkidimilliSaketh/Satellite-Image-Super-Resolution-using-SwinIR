import torch
from .swinir import SwinIR

def create_swinir_model(scale=4, pretrained_path=None, device="cpu"):
    """
    Creates the SwinIR model and optionally loads pre-trained classical SR weights.
    By default, it uses the classical SR architecture (upscale=4, in_chans=3, window_size=8,
    img_range=1., depths=[6, 6, 6, 6, 6, 6], embed_dim=180, num_heads=[6, 6, 6, 6, 6, 6], mlp_ratio=2).
    """
    model = SwinIR(upscale=scale, in_chans=3, img_size=48, window_size=8,
                   img_range=1., depths=[6, 6, 6, 6, 6, 6], embed_dim=180, num_heads=[6, 6, 6, 6, 6, 6],
                   mlp_ratio=2, upsampler='pixelshuffle', resi_connection='1conv')
    
    if pretrained_path is not None:
        import os
        if os.path.exists(pretrained_path):
            pretrained_dict = torch.load(pretrained_path, map_location=torch.device(device))
            
            if 'params_ema' in pretrained_dict:
                state_dict = pretrained_dict['params_ema']
            elif 'params' in pretrained_dict:
                state_dict = pretrained_dict['params']
            else:
                state_dict = pretrained_dict
                
            model.load_state_dict(state_dict, strict=True)
            
            # Print requested diagnostic info to terminal
            print("\n" + "="*50)
            print(f"Loaded Model          : SwinIR Classical SR x{scale}")
            print(f"Pretrained Weights    : {os.path.basename(pretrained_path)}")
            print(f"Scale Factor          : x{scale}")
            print(f"Inference Device      : {device.upper()}")
            print(f"Input Resolution      : Dynamic (Arbitrary patches)")
            print(f"Output Resolution     : Dynamic (Scaled up by x{scale})")
            print("="*50 + "\n")
        else:
            print(f"Warning: Pretrained weights not found at {pretrained_path}. Using random initialization.")
            
    return model.to(device)

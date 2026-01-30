import argparse
import os
from vachanatts.f5_tts_wrapper import VachanaF5TTS

def run_inference(ref_audio, ref_text, gen_text, output_path, speed, model_type):
    if not os.path.exists(ref_audio):
        print(f"Error: Reference audio file not found: {ref_audio}")
        return

    print(f"Initializing VachanaF5TTS (Model: {model_type})...")
    # Singleton pattern in wrapper ensures clean initialization
    tts = VachanaF5TTS(model_type=model_type)
    
    print(f"Generating audio...")
    print(f"Ref Audio: {ref_audio}")
    print(f"Ref Text: {ref_text}")
    print(f"Gen Text: {gen_text}")
    
    tts.clone_voice(
        ref_audio_path=ref_audio,
        ref_text=ref_text,
        gen_text=gen_text,
        output_path=output_path,
        speed=speed
    )
    print(f"Done! Saved to {output_path}")

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Run VachanaF5TTS Inference (PyTorch)")
    parser.add_argument("--ref_audio", type=str, required=True, help="Path to reference audio")
    parser.add_argument("--ref_text", type=str, default="", help="Reference text (if empty, may use ASR or cache)")
    parser.add_argument("--gen_text", type=str, required=True, help="Text to generate")
    parser.add_argument("--output", type=str, default="generated_vachana.wav", help="Output wav path")
    parser.add_argument("--speed", type=float, default=1.0, help="Speech speed")
    parser.add_argument("--model_type", type=str, default="v1", choices=["v1", "v2"], help="Model version (v1 or v2)")
    
    args = parser.parse_args()
    
    run_inference(
        ref_audio=args.ref_audio,
        ref_text=args.ref_text,
        gen_text=args.gen_text,
        output_path=args.output,
        speed=args.speed,
        model_type=args.model_type
    )

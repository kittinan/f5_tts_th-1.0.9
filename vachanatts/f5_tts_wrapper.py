import wave
import numpy as np
import soundfile as sf
from f5_tts_th import TTS
from .config import SpeechConfig
from .voice import AudioChunk

class VachanaF5TTS:
    _instance = None
    _model = None

    def __new__(cls, model_type="v1", vocoder_name="vocos", hf_cache_dir=None):
        if cls._instance is None:
            cls._instance = super(VachanaF5TTS, cls).__new__(cls)
            cls._instance._initialize(model_type, vocoder_name, hf_cache_dir)
        return cls._instance

    def _initialize(self, model_type, vocoder_name, hf_cache_dir):
        if self._model is None:
            self._model = TTS(model=model_type, vocoder_name=vocoder_name, hf_cache_dir=hf_cache_dir)

    def clone_voice(self, ref_audio_path, ref_text, gen_text, output_path=None, speed=1.0):
        """
        Clone voice from reference audio and generate speech.
        
        Args:
            ref_audio_path (str): Path to the reference audio file (wav/mp3/etc.)
            ref_text (str): Transcript of the reference audio.
            gen_text (str): Text to generate speech for.
            output_path (str, optional): Path to save the generated audio. If None, returns audio data.
            speed (float): Speed of the generated speech.
            
        Returns:
            str or np.ndarray: Path to output file if output_path is provided, else audio data.
        """
        wav = self._model.infer(
            ref_audio=ref_audio_path,
            ref_text=ref_text,
            gen_text=gen_text,
            speed=speed
        )
        
        if output_path:
            sf.write(output_path, wav, 24000)
            return output_path
        else:
            return wav

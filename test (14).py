import re
import torch
import soundfile as sf
import torchaudio
import os
from transformers import SpeechT5Processor, SpeechT5ForTextToSpeech, SpeechT5HifiGan
from speechbrain.pretrained import EncoderClassifier

# ---- SETTINGS ----
checkpoint = "weights/checkpoint-4000"
path_to_wav = "ref.wav" 

texts = [
    "Leykin odamlar bir biriga yaqin bo'lishi kerak",
]

# ---- LOAD MODELS ----
device = "cuda" if torch.cuda.is_available() else "cpu"
processor = SpeechT5Processor.from_pretrained(checkpoint)
model = SpeechT5ForTextToSpeech.from_pretrained(checkpoint).to(device)

# Speaker embedding model
spk_model_name = "speechbrain/spkrec-xvect-voxceleb"
speaker_model = EncoderClassifier.from_hparams(
    source=spk_model_name,
    run_opts={"device": device},
    savedir=os.path.join("/tmp", spk_model_name),
)

def create_speaker_embedding(path):
    waveform, sr = torchaudio.load(path)
    if sr != 16000:  # resample to 16kHz
        waveform = torchaudio.functional.resample(waveform, sr, 16000)
    with torch.no_grad():
        emb = speaker_model.encode_batch(waveform.to(device))
        emb = torch.nn.functional.normalize(emb, dim=2)
    return emb.squeeze(0)

# ---- PIPELINE ----
for idx, text in enumerate(texts):
    final_text = text
    
    inputs = processor(text=final_text, return_tensors="pt").to(device)
    
    speaker_embeddings = create_speaker_embedding(path_to_wav)  
    print("raw emb shape:", speaker_embeddings.shape)    

    if speaker_embeddings.dim() == 1:
        speaker_embeddings = speaker_embeddings.unsqueeze(0)

    print("Speaker embedding norm:", torch.norm(speaker_embeddings).item())
    
    # ensure correct device/dtype
    speaker_embeddings = speaker_embeddings.to(device).float()
    print("fixed emb shape:", speaker_embeddings.shape)   
    
    # Vocoder
    vocoder = SpeechT5HifiGan.from_pretrained("microsoft/speecht5_hifigan").to(device)
    
    # Generate speech
    
    speech = model.generate_speech(inputs["input_ids"], speaker_embeddings, vocoder=vocoder)
    # speech = speech / torch.max(torch.abs(speech))
    
    # Save
    sf.write(f"out-{idx}.wav", speech.cpu().numpy(), 16000)
    print("✅ Done! Check 'output.wav'")

    import matplotlib.pyplot as plt
    plt.plot(speech.cpu().numpy())
    plt.savefig(f"waveform_{idx}.png")

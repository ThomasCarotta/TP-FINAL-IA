import os
import json
import time
import tempfile
import re
import unicodedata
import psutil
from pydub import AudioSegment
from jiwer import wer
import whisper  # pip install -U openai-whisper

# --- Normalización de texto ---
def normalize(text):
    text = text.lower()
    text = ''.join(c for c in unicodedata.normalize('NFD', text) if unicodedata.category(c) != 'Mn')
    text = re.sub(r"[^\w\s]", "", text)
    text = re.sub(r"\s+", " ", text).strip()
    return text

# --- Configuración ---
AUDIO_DIR = "Audios_Ejemplo"
REFERENCE_TEXTS = {
    "clm_00610_00010648027.wav": "No te entiendo nada.",
    "clm_00610_00044984049.wav": "La fotografía, el video y el sonido ya pueden integrarse a la lectura en un libro electrónico.",
    "clm_00610_00012855980.wav": "El cerebro humano no es una máquina y es muy difícil de descifrar.",
    "clm_00610_00014761609.wav": "Es muy complicado aprender a escribir código para tiendas en línea.",
    "clm_00610_00015623952.wav": "La granizada destruyó toda la plantación de lechuga.",
    "clm_00610_00018107689.wav": "¿Qué es un atajo?",
    "clm_00610_00040230583.wav": "¿Has visto alguna vez un erizo de mar?",
    "clm_00610_00040639103.wav": "¿Es la crueldad innata al ser humano?",
    "clm_00610_00053988382.wav": "¿Qué necesito saber sobre los masajes antes de que me den uno?",
    "clm_00610_00058948094.wav": "¿Cuál es el libro electrónico más innovador en cuanto a la navegación?",
    "clm_00610_00060618238.wav": "No se que hacer con mi hijo y su mala conducta",
    "clm_00610_00110276898.wav": "¿Cuando es la proxima convencion de articulos de belleza?"
}

# --- Inicializar modelo Whisper ---
# Cambia a "base" si quieres el modelo más grande
model = whisper.load_model("base", device="cpu")  # o "cuda" si tienes GPU

# --- Función de evaluación ---
def evaluate_stt_whisper(audio_path, reference_text):
    # Convertir a WAV mono 16kHz temporal
    sound = AudioSegment.from_file(audio_path)
    sound = sound.set_channels(1).set_frame_rate(16000)
    tmp_wav = tempfile.NamedTemporaryFile(delete=False, suffix=".wav")
    sound.export(tmp_wav.name, format="wav")
    tmp_wav.close()

    # Medición recursos
    process = psutil.Process(os.getpid())
    cpu_start = process.cpu_percent(interval=None)
    mem_start = process.memory_info().rss / (1024 * 1024)  # MB

    # Transcripción
    start_time = time.time()
    result = model.transcribe(tmp_wav.name, language="es")
    transcription = result["text"].strip()
    latency = time.time() - start_time

    # Borrar temporal
    os.unlink(tmp_wav.name)

    # Calcular WER
    error_rate = wer(normalize(reference_text), normalize(transcription)) * 100
    cpu_usage = process.cpu_percent(interval=None) - cpu_start
    mem_usage = (process.memory_info().rss / (1024 * 1024)) - mem_start

    return {
        "Transcripción": transcription,
        "WER (%)": round(error_rate, 2),
        "Latencia (s)": round(latency, 2),
        "CPU (%)": round(cpu_usage, 1),
        "RAM (MB)": round(mem_usage, 1)
    }

# --- Ejecutar ---
results = {}
for audio_file, text in REFERENCE_TEXTS.items():
    audio_path = os.path.join(AUDIO_DIR, audio_file)
    if os.path.exists(audio_path):
        results[audio_file] = evaluate_stt_whisper(audio_path, text)

# --- Mostrar ---
print("\nResultados de Evaluación - Whisper STT")
print("=" * 50)
print(f"{'Audio':<30} | {'WER (%)':<8} | {'Latencia (s)':<12} | {'CPU (%)':<8} | {'RAM (MB)':<8} | Transcripción")
print("-" * 110)
for audio, data in results.items():
    print(
        f"{audio:<30} | {data['WER (%)']:<8} | {data['Latencia (s)']:<12} | "
        f"{data['CPU (%)']:<8} | {data['RAM (MB)']:<8} | {data['Transcripción']}"
    )

# --- Guardar CSV ---
import csv
with open("resultados_whisper.csv", "w", newline="", encoding="utf-8") as csvfile:
    writer = csv.DictWriter(csvfile, fieldnames=["Audio", "WER (%)", "Latencia (s)", "CPU (%)", "RAM (MB)", "Transcripción"])
    writer.writeheader()
    for audio, data in results.items():
        row = {"Audio": audio, **data}
        writer.writerow(row)

print("\nResultados guardados en 'resultados_whisper.csv'")

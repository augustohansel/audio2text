import whisper
import os
import time

ARQUIVO_AUDIO = "audio.ogg"   # coloque o nome do seu arquivo aqui
IDIOMA        = "pt"           # "pt" para português, None para detecção automática
MODELO        = "large"        # tiny | base | small | medium | large
SAIDA_TXT     = "transcricao.txt"
SAIDA_SRT     = "transcricao.srt"   # legenda com timestamps 

def formatar_tempo(segundos: float) -> str:
    ms = int((segundos % 1) * 1000)
    s  = int(segundos) % 60
    m  = (int(segundos) // 60) % 60
    h  = int(segundos) // 3600
    return f"{h:02d}:{m:02d}:{s:02d},{ms:03d}"

def salvar_srt(segmentos, caminho: str):
    with open(caminho, "w", encoding="utf-8") as f:
        for i, seg in enumerate(segmentos, start=1):
            inicio = formatar_tempo(seg["start"])
            fim    = formatar_tempo(seg["end"])
            texto  = seg["text"].strip()
            f.write(f"{i}\n{inicio} --> {fim}\n{texto}\n\n")

def main():
    if not os.path.exists(ARQUIVO_AUDIO):
        print(f"❌ Arquivo '{ARQUIVO_AUDIO}' não encontrado.")
        print("   Verifique se o arquivo está na mesma pasta que este script.")
        return

    print(f"🔊 Arquivo : {ARQUIVO_AUDIO}")
    print(f"🧠 Modelo  : {MODELO}")
    print(f"🌐 Idioma  : {IDIOMA or 'detecção automática'}")
    print()

    print("⏳ Carregando modelo (pode demorar na primeira vez, faz download)...")
    modelo = whisper.load_model(MODELO)
    print("✅ Modelo carregado!\n")

    print("🎙️  Iniciando transcrição...")
    inicio = time.time()

    resultado = modelo.transcribe(
        ARQUIVO_AUDIO,
        language=IDIOMA,
        verbose=True,          
        word_timestamps=False, 
        fp16=True,           
    )

    duracao = time.time() - inicio
    print(f"\n✅ Transcrição concluída em {duracao/60:.1f} minutos.\n")

    with open(SAIDA_TXT, "w", encoding="utf-8") as f:
        f.write(resultado["text"].strip())
    print(f"📄 Texto salvo em: {SAIDA_TXT}")

    salvar_srt(resultado["segments"], SAIDA_SRT)
    print(f"🕒 Legenda salva em: {SAIDA_SRT}")

    print("\n── Prévia (primeiros 500 caracteres) ──────────────────")
    print(resultado["text"][:500].strip())
    print("───────────────────────────────────────────────────────")

if __name__ == "__main__":
    main()
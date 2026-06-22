"""
Generador de descripciones con modelo LOCAL (Phi-3).

Requisitos:
    pip install transformers torch accelerate

Uso:
    python generador_local_opt.py SS-x-Vivienda_21-8-24.json salida.json
"""

import json
import os
import re
import sys
import time

MODEL_ID = "microsoft/Phi-3-mini-4k-instruct"

BATCH_SIZE = 16
MAX_NEW_TOKENS = 180        # un párrafo analítico
TEMPERATURE = 0.8           # algo de variedad entre textos
GUARDAR_CADA = 50           # registros entre escrituras del JSON parcial
CHECKPOINT = "progreso.jsonl"

SISTEMA = (
    "Eres un analista socioeconómico. Redactas descripciones objetivas y "
    "analíticas en español, basadas SOLO en los datos dados. Reglas que "
    "SIEMPRE cumples: no inventes información ni cifras; no cambies nombres de "
    "provincia, cantón o distrito; escribe exactamente un único párrafo; sin "
    "títulos, listas ni viñetas; no dejes frases incompletas; no repitas las "
    "instrucciones ni escribas etiquetas como 'Descripción:'."
)

EJEMPLO = (
    "El distrito de Colorado en la provincia de Guanacaste, específicamente en "
    "el cantón de Abangares, muestra una composición de 409 viviendas donde cada "
    "una mantiene un estado físico de calidad, lo que indica una infraestructura "
    "de vivienda sólida y mantenimiento adecuado. La ausencia total de pobreza "
    "dentro del área sugiere un alto nivel de desarrollo económico y acceso a "
    "recursos, lo que favorece un entorno de vida próspero y seguro."
)


def construir_mensajes(item):
    user = (
        "Genera una descripción analítica y objetiva de al menos 200 caracteres, "
        "con tono de análisis socioeconómico, basada en estos datos:\n\n"
        f"Provincia: {str(item['Provincia']).title()}\n"
        f"Cantón: {str(item['Canton']).title()}\n"
        f"Distrito: {str(item['Distrito']).title()}\n"
        f"Estado físico de vivienda: {item['snb001_estadoFisVivienda']}\n"
        f"Estado de pobreza: {item['Estado Pobreza']}\n"
        f"Cantidad de viviendas: {item['Recuento de snb001_id_vivienda']}\n\n"
        "Si el estado de pobreza es 'Por investigar', trátalo como dato aún no "
        "clasificado, sin inventar una condición.\n\n"
        f"Usa este párrafo solo como referencia de estilo, sin copiarlo:\n{EJEMPLO}"
    )
    return [{"role": "system", "content": SISTEMA},
            {"role": "user", "content": user}]


def limpiar(texto):
    """Deja un único párrafo, sin etiquetas y terminado en oración completa."""
    t = " ".join(texto.split()).strip()
    t = re.sub(r"^(Descripci[oó]n|Respuesta)\s*:\s*", "", t, flags=re.I)
    # Recorta cualquier oración final incompleta (hasta el último punto).
    if "." in t:
        t = t[: t.rfind(".") + 1]
    return t.strip()


# --------------------------------------------------------------------------- #
# Checkpoint / reanudación
# --------------------------------------------------------------------------- #

def cargar_progreso():
    hechos = {}
    if os.path.exists(CHECKPOINT):
        with open(CHECKPOINT, "r", encoding="utf-8") as f:
            for linea in f:
                linea = linea.strip()
                if linea:
                    r = json.loads(linea)
                    hechos[r["idx"]] = r["descripcion"]
    return hechos


def anexar_progreso(pares):
    with open(CHECKPOINT, "a", encoding="utf-8") as f:
        for idx, desc in pares:
            f.write(json.dumps({"idx": idx, "descripcion": desc}, ensure_ascii=False) + "\n")


# --------------------------------------------------------------------------- #
# Núcleo (independiente del modelo, para poder probar la lógica)
# --------------------------------------------------------------------------- #

def procesar(entrada, salida, generar_lote):
    """generar_lote(items) -> lista de descripciones, en el mismo orden."""
    with open(entrada, "r", encoding="utf-8") as f:
        data = json.load(f)

    hechos = cargar_progreso()
    pendientes = [i for i in range(len(data)) if i not in hechos]
    print(f"Total: {len(data)} | hechos: {len(hechos)} | pendientes: {len(pendientes)}")

    inicio = time.time()
    procesados = 0
    for ini in range(0, len(pendientes), BATCH_SIZE):
        idxs = pendientes[ini:ini + BATCH_SIZE]
        descripciones = generar_lote([data[i] for i in idxs])
        anexar_progreso(list(zip(idxs, descripciones)))
        for i, desc in zip(idxs, descripciones):
            hechos[i] = desc
        procesados += len(idxs)

        ritmo = (time.time() - inicio) / procesados
        restan = (len(pendientes) - procesados) * ritmo
        print(f"  {len(hechos)}/{len(data)}  (~{restan/60:.1f} min restantes)")

        if procesados % GUARDAR_CADA < BATCH_SIZE:
            _volcar(data, hechos, salida)

    _volcar(data, hechos, salida)
    print(f"\nListo: {salida}  |  tiempo: {(time.time()-inicio)/60:.1f} min")


def _volcar(data, hechos, salida):
    for i, item in enumerate(data):
        item["descripcion"] = hechos.get(i, "")
    with open(salida, "w", encoding="utf-8") as f:
        json.dump(data, f, ensure_ascii=False, indent=4)


# --------------------------------------------------------------------------- #
# Carga del modelo y generación por lotes (la parte que usa Phi-3)
# --------------------------------------------------------------------------- #

def construir_generador():
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer, pipeline

    device = "cuda" if torch.cuda.is_available() else "cpu"
    dtype = torch.float16 if device == "cuda" else torch.float32
    print(f"Dispositivo: {device} ({dtype})")

    tok = AutoTokenizer.from_pretrained(MODEL_ID)
    if tok.pad_token_id is None:
        tok.pad_token = tok.eos_token
    tok.padding_side = "left"

    model = AutoModelForCausalLM.from_pretrained(
        MODEL_ID,
        dtype=dtype,
        device_map="auto",
        attn_implementation="eager",
    )
    pipe = pipeline("text-generation", model=model, tokenizer=tok)

    def generar_lote(items):
        prompts = [
            tok.apply_chat_template(construir_mensajes(it), tokenize=False,
                                    add_generation_prompt=True)
            for it in items
        ]
        salidas = pipe(
            prompts,
            max_new_tokens=MAX_NEW_TOKENS,
            do_sample=True,
            temperature=TEMPERATURE,
            batch_size=len(prompts),
            return_full_text=False,
            pad_token_id=tok.eos_token_id,
        )
        return [limpiar(o[0]["generated_text"]) for o in salidas]

    return generar_lote


if __name__ == "__main__":
    entrada = sys.argv[1] if len(sys.argv) > 1 else "SS-x-Vivienda_21-8-24.json"
    salida = sys.argv[2] if len(sys.argv) > 2 else "salida_local.json"
    procesar(entrada, salida, construir_generador())
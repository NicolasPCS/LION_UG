import sys
import os
import argparse
import json
import torch
sys.path.append('.')
from utils.eval_helper import compute_score 

parser = argparse.ArgumentParser()
parser.add_argument("--samples", help="Path to generated samples .pth")
parser.add_argument("--ref", help="Path to reference .pth")
parser.add_argument("--output_json", help="Path to output JSON file")

args = parser.parse_args()

# Ejecutar el cómputo
# resultados es un diccionario con MMD, COV, 1-NNA, JSD, etc.
results = compute_score(args.samples, ref_name=args.ref, norm_box=True)

# Lógica para guardar en JSON
if args.output_json:
    output_data = {}
    
    # 1. Cargar datos existentes si el archivo ya existe
    if os.path.exists(args.output_json):
        try:
            with open(args.output_json, 'r') as f:
                output_data = json.load(f)
        except json.JSONDecodeError:
            output_data = {}

    # 2. Limpiar resultados y agregar los paths de referencia
    clean_results = {}
    
    # Agregamos los paths explícitamente al JSON
    clean_results["path_samples"] = args.samples
    clean_results["path_ref"] = args.ref

    for k, v in results.items():
        if isinstance(v, torch.Tensor):
            # Manejo de tensores de un solo elemento o listas de tensores
            try:
                clean_results[k] = v.item()
            except:
                clean_results[k] = v.tolist()
        elif isinstance(v, (float, int, str)):
            clean_results[k] = v
        elif isinstance(v, dict):
            # Por si compute_score devuelve diccionarios anidados
            clean_results[k] = v
            
    # Usamos el nombre del archivo o el path completo como clave principal
    output_data[args.samples] = clean_results

    # 3. Guardar el JSON actualizado
    with open(args.output_json, 'w') as f:
        json.dump(output_data, f, indent=4)
    
    print(f"✅ Resultados guardados en {args.output_json}")
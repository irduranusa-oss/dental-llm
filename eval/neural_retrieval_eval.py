"""Deterministic synthetic retrieval benchmark; real local model, no providers."""
from __future__ import annotations
import json
import os
import time
from server.memory_retrieval import hybrid_retrieve
from server.neural_embeddings import LocalE5Encoder
from tests.test_nachgpt_memory_evidence_matrix import FULL, memory, packet, principal

DOCUMENTS = {
    "SINTER": "Zirconia restoration milling and furnace sintering thermal cycle",
    "SCAN": "Digital intraoral scan and registration of maxillary and mandibular STL meshes",
    "DICOM": "Three-dimensional cone-beam computed tomography volume alignment and segmentation",
    "BITE": "Registro intermaxilar, dimension vertical de oclusion, relacion centrica",
    "SHADE": "Caracterizacion cromatica y seleccion de tono de la restauracion ceramica",
    "TRACK": "Shipment tracking numbers and courier packages delivered to clinics",
    "PORTAL": "Secure customer portal magic link for uploading missing case files",
    "MANAGE": "Employee vacation schedule and payroll administration",
}
CASES = (
    ("como se cuece la zirconia en el horno", "SINTER"),
    ("protocolo de fresado y sinterizado", "SINTER"),
    ("alinear escaneo de ambas arcadas", "SCAN"),
    ("digital impression upper and lower meshes", "SCAN"),
    ("segmentacion de tomografia volumetrica", "DICOM"),
    ("registration of cone beam volume", "DICOM"),
    ("record vertical dimension of occlusion", "BITE"),
    ("how to select a ceramic restoration shade", "SHADE"),
    ("rastrear paquete enviado al consultorio", "TRACK"),
    ("tracking number of a delivery", "TRACK"),
    ("enlace de acceso para subir archivos faltantes", "PORTAL"),
    ("calendario de vacaciones y nomina del personal", "MANAGE"),
)


def run(model_dir: str) -> dict:
    enc = LocalE5Encoder(model_dir)
    doc = packet(memory(**FULL))
    doc["categories"]["training"]["results"] = [
        {"document_id": key, "excerpt": text, "score": 1.0} for key,text in DOCUMENTS.items()
    ]
    reports = {}
    for label, model in (("hashed_baseline", None), ("neural_hybrid", enc)):
        ranks, elapsed = [], []
        for query, target in CASES:
            started = time.perf_counter()
            out = hybrid_retrieve(query, doc, encoder=model, principal=principal(), top_k=16)
            elapsed.append(time.perf_counter() - started)
            ids = [row["document_id"] for row in out["results"]]
            ranks.append(ids.index(target)+1 if target in ids else 0)
        reports[label] = {"top1": sum(r==1 for r in ranks), "top3": sum(0<r<=3 for r in ranks),
                          "mrr": round(sum(1/r for r in ranks if r)/len(ranks),4),
                          "mean_ms": round(sum(elapsed)*1000/len(elapsed),1), "ranks": ranks}
    return {"cases":len(CASES), "model":enc.name, "gpu":False,"providers_called":False,"metrics":reports}


if __name__ == "__main__":
    report = run(os.environ["TLANTE_E5_MODEL_DIR"])
    print(json.dumps(report, ensure_ascii=False, sort_keys=True))

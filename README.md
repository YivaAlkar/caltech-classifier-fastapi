# caltech-classifier-fastapi

Colab'de egitilen ResNet50 tabanli modelin (Caltech101 alt kumesi) FastAPI ile Docker uzerinde sunulmasi.
Yuklenen goruntunun sinifi JSON olarak doner.

## Calistirma

```bash
git clone <repo-url>
cd caltech-classifier-fastapi
docker-compose up --build
```

Servis `http://localhost:7001` adresinde calisir. Swagger arayuzu: `http://localhost:7001/docs`

Imaj `python:3.11-slim` tabanlidir; ARM tabanli Mac'lerde (Apple Silicon) `linux/arm64` olarak, diger sistemlerde kendi mimarisinde derlenir.

## Kullanim

```bash
curl -X POST http://localhost:7001/predict -F "file=@ornek.jpg"
```

Cevap:

```json
{"label": "Faces", "probability": 0.9998}
```

| Endpoint | Aciklama |
|---|---|
| `GET /` | Servis durumu ve model siniflari |
| `POST /predict` | `file` alani ile goruntu yuklenir, sinif ve olasilik doner |

## Yapi

```
app/main.py      FastAPI uygulamasi
app/model.py     Model mimarisi ve tahmin
model/           detector.pth (agirliklar), lb.pickle (etiket kodlayici)
Dockerfile
docker-compose.yml
requirements.txt
```

# rubert-mini-frida inference service

Сервис:
- принимает текст через `POST /embed`
- возвращает эмбеддинг
- загружает модель один раз при старте
- имеет `GET /health`
- запускается через Docker

Также написан скрипт для бенчмарка.

## Почему я выбрал FastAPI

Выбран FastAPI потому что он:
- простой
- был в примере
- легко запускается через uvicorn и Docker
- единственное чем я вроде умею пользоваться хахахах

## Структура проекта

```text
project_2/
├── app/
│   ├── main.py
│   ├── model.py
│   └── schemas.py
├── benchmark/
│   ├── benchmark.py
│   └── texts.txt
├── Dockerfile
├── requirements.txt
└── README.md
```

## Запуск локально

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
uvicorn app.main:app --host 127.0.0.1 --port 8000
```

Проверка:

```bash
curl http://127.0.0.1:8000/health
```

```bash
curl -X POST http://127.0.0.1:8000/embed \
  -H "Content-Type: application/json" \
  -d '{"text":"Привет, мир"}'
```

## Запуск через Docker

```bash
docker build -t rubert-mini-frida-service .
docker run --rm -p 8000:8000 rubert-mini-frida-service
```

## Выбранные метрики

Для бенчмарка выбраны:
- **Latency P50 / P95 / P99**
- **Throughput (RPS)**
- **CPU usage**
- **Memory usage**

### Почему именно они

- Они написаны в задании как пример...
- Latency P50 / P95 / P99 показывают скорость ответа сервиса.
- RPS показывает, сколько запросов сервис обрабатывает в секунду.
- CPU usage показывает, насколько сервис упирается в вычисления.
- Memory usage показывает, стабильно ли сервис держит модель в памяти и нет ли роста потребления.

## Бенчмарк

Запуск:

```bash
lsof -i :8000
python3 benchmark/benchmark.py --requests 100 --concurrency 10 --pid <PID>
```

## Результаты

| Сценарий | Requests | Concurrency | Success rate | RPS | P50, ms | P95, ms | P99, ms | CPU avg, % | CPU max, % | Memory avg, MB |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 1 поток | 100 | 1 | 100% | 103.11 | 9.79 | 11.03 | 11.31 | 37.9 | 49.3 | 504.2 |
| 5 потоков | 100 | 5 | 100% | 152.97 | 32.42 | 39.31 | 40.93 | 73.8 | 109.6 | 504.44 |
| 10 потоков | 100 | 10 | 100% | 105.53 | 66.75 | 353.96 | 358.67 | 71.42 | 145.1 | 502.76 |

## Короткий вывод

Ну вроде сервис норм работает стабильно и без ошибок  
Лучший результат на тестовой машине получился при `concurrency = 5`: в этом режиме был максимальный `RPS` при низких задержках.  
При `concurrency = 10` хвостовые задержки резко выросли, значит сервис начинает упираться в ресурсы CPU.  
Память во всех тестах оставалась стабильной:)
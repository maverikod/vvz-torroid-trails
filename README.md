# toro-tail-experiment

Лаконичный каркас PyPI-пакета для численного эксперимента на тороидальном источнике.
См. `docs/tech_spec.md` для полного ТЗ.

## Установка (локально)
```bash
pip install -e .
```

## Запуск
```bash
toro-solver --config examples/sample_config.yaml
```

Результаты и отчёты будут сохранены в `out_dir`, указанном в конфиге.

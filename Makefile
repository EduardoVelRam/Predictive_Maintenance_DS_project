.PHONY: install test demo download train app
install:
	python -m pip install -e '.[app,dev]'
test:
	python -m pytest -q
demo:
	mantenimiento entrenar --demo
download:
	mantenimiento descargar
train:
	mantenimiento entrenar
app:
	streamlit run app/dashboard.py

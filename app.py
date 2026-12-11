"""
EXPERIENCIA "CLASSES COMBINADAS" - aplicacao web (Streamlit).

Em vez de dizer UM dano por imagem, esta app mostra TODOS
os danos que o modelo encontra na fotografia: a probabilidade de cada um dos 6
danos (somando as probabilidades das classes combinadas que o contem), os danos
previstos e o mais grave.

Versao principal: o ENSEMBLE v2 + v3 (pasta modelo/, TensorFlow Lite, um limiar
por dano). Se a pasta ../versoes_anteriores existir, a barra lateral deixa
escolher tambem a v3, v2, v1 e o modelo entregue na Meta 3 (que so diz UM dano
por fotografia - serve para comparar).

Correr localmente: streamlit run app.py
"""

import os
import io
import json
import time
import hashlib

import numpy as np
import pandas as pd
import altair as alt
import streamlit as st
from PIL import Image, ImageOps

DANOS = ['Peca_em_Falta', 'Vidro_Partido', 'Farol_Partido', 'Amolgadela', 'Rasgao', 'Risco']   # por gravidade
NOMES = {'Peca_em_Falta': 'Peça em falta', 'Vidro_Partido': 'Vidro partido', 'Farol_Partido': 'Farol partido',
         'Amolgadela': 'Amolgadela', 'Rasgao': 'Rasgão', 'Risco': 'Risco'}

PASTA_APP = os.path.dirname(os.path.abspath(__file__))
PRINCIPAL = 'Ensemble v2 + v3 (principal)'
VERSOES = {PRINCIPAL: os.path.join(PASTA_APP, 'modelo')}
for pasta, nome in [('v3_finetuning_gpu', 'v3 - fine-tuning na GPU'), ('v2_duas_cabecas', 'v2 - duas cabeças'),
                    ('v1_combinacoes', 'v1 - combinações (1 cabeça)'),
                    ('meta3_um_dano', 'Meta 3 - só um dano por foto (entregue)')]:
    for raiz in (PASTA_APP, os.path.join(PASTA_APP, '..')):   # ao lado do app.py (GitHub) ou acima (pasta da experiencia)
        p = os.path.join(raiz, 'versoes_anteriores', pasta, 'modelo')
        if os.path.exists(os.path.join(p, 'classes.json')) and nome not in VERSOES:
            VERSOES[nome] = os.path.abspath(p)
st.set_page_config(page_title='Rust in Peace - Todos os danos', page_icon='🚗', layout='wide')


@st.cache_resource(show_spinner='A carregar o modelo...')
def carregar_modelo(PASTA_MODELO):
    os.environ.setdefault('TF_CPP_MIN_LOG_LEVEL', '2')
    import tensorflow as tf
    with open(os.path.join(PASTA_MODELO, 'classes.json'), encoding='utf-8') as f:
        info = json.load(f)
    with open(os.path.join(PASTA_MODELO, 'config.json'), encoding='utf-8') as f:
        cfg = json.load(f)
    if 'matriz_classes_danos' not in info:          # Meta 3: 6 classes, um dano por fotografia
        info = {**info, 'tipo': 'um_dano', 'danos': DANOS, 'nomes_danos': [NOMES[x] for x in DANOS],
                'nomes_classes': [NOMES[c] for c in info['classes']],
                'matriz_classes_danos': [[float(c == x) for x in DANOS] for c in info['classes']],
                'descodificacao': {'modo': 'classe', 'limiar': 0.5}}
    t, n = cfg['tamanho_imagem'], len(info['classes'])
    tfl = os.path.join(PASTA_MODELO, 'modelo_final.tflite')
    if info.get('formato') == 'tflite' and os.path.exists(tfl):
        with open(tfl, 'rb') as f:       # ler em Python: no Windows o TFLite nao abre caminhos com 'º'
            conteudo = f.read()
        it = tf.lite.Interpreter(model_content=conteudo, num_threads=os.cpu_count() or 2)
        it.allocate_tensors()
        ent = it.get_input_details()[0]['index']
        saidas = {int(s['shape'][-1]): s['index'] for s in it.get_output_details()}

        def modelo(x):
            it.set_tensor(ent, x.astype(np.float32))
            it.invoke()
            return it.get_tensor(saidas[n])[0], (it.get_tensor(saidas[6])[0] if 6 in saidas and n != 6 else None)
    else:
        k = tf.keras.models.load_model(os.path.join(PASTA_MODELO, 'modelo_final.keras'), compile=False)

        def modelo(x):
            s = k(x, training=False)
            if isinstance(s, (list, tuple)):                 # v2/v3: [combinacoes, dano mais grave]
                return np.asarray(s[0])[0], np.asarray(s[1])[0]
            return np.asarray(s)[0], None
    modelo(np.zeros((1, t, t, 3), np.float32))
    return modelo, info, cfg


def prever(modelo, x, tta):
    """Probabilidades das combinacoes e do dano mais grave (com TTA: media com a imagem espelhada)."""
    pB, pA = modelo(x)
    if tta:
        pBf, pAf = modelo(x[:, :, ::-1, :].copy())
        pB = (pB + pBf) / 2
        pA = None if pA is None else (pA + pAf) / 2
    return pB, pA


def preprocessar(dados, tamanho):
    """O MESMO pre-processamento do treino: rotacao EXIF, RGB, 224x224 bilinear, 0-255."""
    im = ImageOps.exif_transpose(Image.open(io.BytesIO(dados))).convert('RGB')
    return im, np.asarray(im.resize((tamanho, tamanho), Image.BILINEAR), dtype=np.float32)[None]


def danos_previstos(prob, M, modo, limiar):
    """Igual a comum.descodificar_danos: 'classe' = danos da classe mais provavel;
    'marginal' = cada dano com probabilidade (soma das classes que o contem) >= limiar
    (limiar pode ser um numero ou um por dano - v3)."""
    marg = prob @ M
    if modo == 'classe':
        return M[int(prob.argmax())].astype(bool), marg
    sel = marg >= np.asarray(limiar)
    if not sel.any():
        sel[int(marg.argmax())] = True
    return sel, marg


def grafico_danos(marg, sel, nomes, limiar=None):
    df = pd.DataFrame({'Dano': nomes, 'Probabilidade': marg, 'Previsto': sel})
    if limiar is not None:
        df['Limiar'] = np.broadcast_to(np.asarray(limiar, float), (len(nomes),))
    df = df[(df['Probabilidade'] >= 0.005) | df['Previsto']]     # tira os danos com 0% (nao vistos)
    nomes = df['Dano'].tolist()
    df['Texto'] = (100 * df['Probabilidade']).map(lambda v: f'{v:.0f}%')
    base = alt.Chart(df).encode(
        y=alt.Y('Dano:N', sort=nomes, title=None),
        x=alt.X('Probabilidade:Q', scale=alt.Scale(domain=[0, 1.15]),
                axis=alt.Axis(format='%', values=[0, 0.25, 0.5, 0.75, 1]), title=None),
        tooltip=['Dano', alt.Tooltip('Probabilidade:Q', format='.1%')])
    barras = base.mark_bar(cornerRadiusEnd=4, height=18).encode(
        color=alt.condition('datum.Previsto', alt.value('#2a78d6'), alt.value('#c9d6e8')))
    texto = base.mark_text(align='left', dx=4, color='#52514e').encode(text='Texto:N')
    camadas = barras + texto
    if limiar is not None:                         # marca do limiar de cada dano, na mesma linha da barra
        camadas += base.mark_tick(color='#52514e', thickness=2, size=24).encode(
            x='Limiar:Q', tooltip=['Dano', alt.Tooltip('Limiar:Q', format='.2f')])
    return camadas.properties(height=34 * len(nomes))


with st.sidebar:
    VERSAO = st.selectbox('Versão do modelo', list(VERSOES), index=0) if len(VERSOES) > 1 else PRINCIPAL
PASTA_MODELO = VERSOES[VERSAO]
try:
    modelo, info, cfg = carregar_modelo(PASTA_MODELO)
except Exception as e:
    st.error(f'Não foi possível carregar o modelo de {PASTA_MODELO}: {e}')
    st.stop()

M = np.array(info['matriz_classes_danos'], dtype=float)
MODO_GRAVE = info.get('grave', 'conjunto')          # v2: 'cabeca_A', 'marginal', 'media' ou 'conjunto'
MODO_LISTA = info.get('lista', 'so_B')              # v2: 'B_mais_grave' junta o mais grave a lista
G = np.zeros_like(M)
G[np.arange(len(M)), M.argmax(1)] = 1               # dano mais grave de cada combinacao
NOMES_DANOS = info['nomes_danos']
MODO, LIM = info['descodificacao']['modo'], float(info['descodificacao']['limiar'])
if info.get('limiares_por_dano'):                    # v3: um limiar por dano
    MODO, LIM = 'marginal', np.array(info['limiares_por_dano'], dtype=float)
TTA = bool(info.get('tta', False))
UM_DANO = info.get('tipo') == 'um_dano'
TAM = cfg['tamanho_imagem']
if 'historico' not in st.session_state:
    st.session_state.historico = []

with st.sidebar:
    st.header('Sobre o modelo')
    met, met3 = cfg.get('metricas_teste', {}), cfg.get('metricas_teste_referencia_grave', {})
    if UM_DANO:                                    # Meta 3
        st.markdown(
            f"**Rede base:** {cfg.get('backbone', '?')} (ImageNet) + fine-tuning  \n"
            f"**Classes:** 6 (um dano por fotografia: o mais grave)  \n"
            f"**Balanceamento:** {cfg.get('balanceamento', '?')}  \n"
            f"**Formato:** keras  \n"
            f"**Parâmetros:** {cfg.get('parametros_total', 0):,}".replace(',', ' '))
        st.subheader('No teste da Meta 3')
        st.markdown(f"Acerto: **{met.get('Accuracy', 0):.1%}** (IC95% {met.get('IC95_inf', 0):.1%} a "
                    f"{met.get('IC95_sup', 0):.1%})  \nF1 macro {met.get('F1_macro', 0):.3f} · "
                    f"AUC {met.get('AUC_macro_ovr', 0):.3f}")
        st.info('Modelo entregue na Meta 3 (divisão dos dados da Meta 1, diferente da da experiência). '
                'Só diz UM dano por fotografia - serve para comparar com as versões da experiência.')
    else:                                          # versoes da experiencia
        st.markdown(
            f"**Features:** {cfg.get('features', '?')} (ImageNet)  \n"
            f"**Classes:** {cfg.get('n_classes', '?')} combinações de danos  \n"
            f"**Versão do modelo:** {cfg.get('versao', 1)}  \n"
            f"**Formato:** {cfg.get('formato', 'keras')}" + (' + TTA (imagem espelhada)' if TTA else '') + "  \n"
            f"**Descodificação:** {MODO}" + ((f" (limiar {LIM:.2f})" if np.ndim(LIM) == 0 else
                                              ' (limiar por dano: ' + ', '.join(f'{v:.2f}' for v in LIM) + ')')
                                             if MODO == 'marginal' else '') + "  \n"
            f"**Dano mais grave:** {MODO_GRAVE}  \n"
            f"**Parâmetros:** {cfg.get('parametros_total', 0):,}".replace(',', ' '))
        st.subheader('No conjunto de teste')
        st.markdown(
            f"| | Todos os danos (esta app) | Um dano por foto |\n|---|---|---|\n"
            f"| Danos encontrados (recall) | {met.get('Todos_recall_danos', 0):.0%} | {met3.get('Todos_recall_danos', 0):.0%} |\n"
            f"| Sobreposição (Jaccard) | {met.get('Todos_Jaccard', 0):.2f} | {met3.get('Todos_Jaccard', 0):.2f} |\n"
            f"| Acerto no dano mais grave | {met.get('Grave_accuracy', 0):.0%} | {met3.get('Grave_accuracy', 0):.0%} |")
        st.info('Experiência autónoma com classes combinadas. O modelo assume que a fotografia mostra danos; '
                'não tem a opção "sem dano".')
    if st.button('Limpar histórico', use_container_width=True):
        st.session_state.historico = []

st.title('🚗 Rust in Peace — todos os danos de uma fotografia')
st.caption('Experiência com classes combinadas · Inteligência Computacional 2026/27 · ISEC · João Pinheiro e André Dias')

origem = st.radio('Origem da imagem', ['📁 Carregar ficheiro(s)', '📷 Câmara'], horizontal=True)
if origem.startswith('📁'):
    ficheiros = st.file_uploader('Escolha uma ou mais fotografias', type=['jpg', 'jpeg', 'png', 'webp', 'bmp'],
                                 accept_multiple_files=True)
else:
    foto = st.camera_input('Tire uma fotografia ao dano')
    ficheiros = [foto] if foto is not None else []

for f in ficheiros or []:
    dados = f.getvalue()
    try:
        imagem, x = preprocessar(dados, TAM)
    except Exception:
        st.error(f'{f.name}: não é uma imagem válida.')
        continue
    t0 = time.perf_counter()
    prob, prob_grave = prever(modelo, x, TTA)
    ms = (time.perf_counter() - t0) * 1000
    sel, marg = danos_previstos(prob, M, MODO, LIM)
    if MODO_GRAVE == 'conjunto' or (prob_grave is None and MODO_GRAVE in ('cabeca_A', 'media')):
        grave = int(np.argmax(sel))
    else:
        pg_B = prob @ G
        grave = int(np.argmax({'marginal': pg_B, 'cabeca_A': prob_grave,
                               'media': 0.5 * (pg_B + (prob_grave if prob_grave is not None else pg_B))}[MODO_GRAVE]))
    if MODO_LISTA == 'B_mais_grave':
        sel = sel.copy(); sel[grave] = True
    encontrados = [n for n, s in zip(NOMES_DANOS, sel) if s]     # ja por ordem de gravidade
    st.divider()
    c1, c2 = st.columns([1, 1.2], gap='large')
    with c1:
        st.image(imagem, caption=f'{f.name} ({imagem.width}×{imagem.height})', use_container_width=True)
    with c2:
        st.caption('Danos encontrados')
        st.markdown('### ' + ' · '.join(encontrados))
        st.markdown(f"Mais grave: **{NOMES_DANOS[grave]}**")
        st.altair_chart(grafico_danos(marg, sel, NOMES_DANOS, LIM if MODO == 'marginal' else None),
                        use_container_width=True)
        k = int(prob.argmax())
        if UM_DANO:
            st.caption(f"Probabilidade de cada classe (somam 100%: o modelo escolhe UMA) · {ms:.0f} ms")
        else:
            st.caption(f"Combinação mais provável: {info['nomes_classes'][k]} ({prob[k]:.0%}) · {ms:.0f} ms")
    chave = hashlib.md5(dados).hexdigest() + VERSAO
    if chave not in {h['_id'] for h in st.session_state.historico}:
        st.session_state.historico.insert(0, {'_id': chave, 'Hora': time.strftime('%H:%M:%S'), 'Imagem': f.name,
                                              'Versão': VERSAO.split(' (')[0],
                                              'Danos encontrados': ', '.join(encontrados),
                                              **{n: float(p) for n, p in zip(NOMES_DANOS, marg)}})

if st.session_state.historico:
    st.divider()
    st.subheader(f'Histórico desta sessão ({len(st.session_state.historico)} imagens)')
    hist = pd.DataFrame(st.session_state.historico).drop(columns='_id')
    st.dataframe(hist, hide_index=True, use_container_width=True,
                 column_config={n: st.column_config.ProgressColumn(n, format='%.2f', min_value=0, max_value=1)
                                for n in NOMES_DANOS})

import streamlit as st
import pandas as pd
import numpy as np
import json
import plotly.express as px
import plotly.graph_objects as go
from langchain_experimental.agents import create_pandas_dataframe_agent
from langchain_google_genai import ChatGoogleGenerativeAI
import os
from dotenv import load_dotenv

# ── Konfigurasi API Key Google ───────────────────────────────────────────────
# Memuat environment variables dari file .env
load_dotenv()

# ── Model yang digunakan ─────────────────────────────────────────────────────
# Menggunakan Gemini 3.1 Flash Lite sesuai request pengguna.
# Model ini terbukti aktif dan terdaftar di API Google GenAI.
GEMINI_MODEL = "gemini-3.1-flash-lite"


# ═══════════════════════════════════════════════════════════════════════════════
# FUNGSI PEMBANTU (HELPER FUNCTIONS)
# ═══════════════════════════════════════════════════════════════════════════════


def extract_pdf_text(uploaded_file):
    """Ekstrak teks dari file PDF yang diunggah menggunakan PyPDF2."""
    try:
        from PyPDF2 import PdfReader
        reader = PdfReader(uploaded_file)
        text = ""
        for page in reader.pages:
            extracted = page.extract_text()
            if extracted:
                text += extracted + "\n"
        return text.strip()
    except Exception as e:
        st.warning(f"⚠️ Gagal mengekstrak teks PDF: {e}")
        return ""


def build_schema_summary(all_dfs):
    """
    Buat ringkasan skema teks dari semua tabel yang diunggah untuk LLM.
    Hanya mengirimkan METADATA (nama kolom, tipe data, dan contoh nilai) —
    bukan baris data mentah — untuk menghemat token.
    """
    summary = ""
    for name, df in all_dfs.items():
        summary += f"\n### Tabel: `{name}`\n"
        summary += f"- Jumlah Baris: {len(df)}, Kolom: {len(df.columns)}\n"
        summary += "- Kolom & Tipe Data:\n"
        for col in df.columns:
            dtype = str(df[col].dtype)
            sample_vals = df[col].dropna().head(3).tolist()
            sample_str = ", ".join(str(v) for v in sample_vals)
            summary += f"  - `{col}` ({dtype}) — contoh: [{sample_str}]\n"
    return summary


def build_context_summary(df: pd.DataFrame, max_sample_rows: int = 10) -> str:
    """
    Bangun ringkasan konteks dataframe yang DIOPTIMALKAN untuk LLM:
    - TIDAK mengirim semua baris mentah (untuk mencegah token exhaustion)
    - Mengirim: skema kolom, statistik deskriptif, dan sampel kecil (head + tail)

    Agen LangChain tetap menjalankan kode Python secara lokal pada df penuh.
    LLM hanya menerima ringkasan terstruktur ini untuk menjawab pertanyaan bisnis.
    """
    # 1. Skema kolom
    schema_lines = []
    for col in df.columns:
        dtype = str(df[col].dtype)
        nunique = df[col].nunique()
        schema_lines.append(f"  - `{col}` ({dtype}), nilai unik: {nunique}")
    schema_str = "\n".join(schema_lines)

    # 2. Statistik deskriptif (hanya kolom numerik)
    numeric_df = df.select_dtypes(include=np.number)
    if not numeric_df.empty:
        desc = numeric_df.describe().round(2).to_string()
    else:
        desc = "Tidak ada kolom numerik."

    # 3. Sampel representatif (head + tail) — dibatasi agar tidak membanjiri token
    actual_rows = min(max_sample_rows, len(df))
    head_sample = df.head(actual_rows).to_string(index=False, max_cols=20)
    tail_sample = df.tail(actual_rows).to_string(index=False, max_cols=20)

    # 4. Kolom kategoris teratas
    cat_summary = ""
    cat_cols = df.select_dtypes(include="object").columns[:5]
    for col in cat_cols:
        top_vals = df[col].value_counts().head(5)
        cat_summary += f"\n  - `{col}`: {top_vals.to_dict()}"

    context = f"""
## Ringkasan Dataset (Metadata)
- Total baris: {len(df):,}
- Total kolom: {len(df.columns)}

## Skema Kolom
{schema_str}

## Statistik Deskriptif (Kolom Numerik)
{desc}

## Sampel Data — {actual_rows} baris pertama
{head_sample}

## Sampel Data — {actual_rows} baris terakhir
{tail_sample}

## Distribusi Nilai Kategoris (Teratas)
{cat_summary if cat_summary else "Tidak ada kolom kategoris."}
"""
    return context.strip()


def ai_smart_merge(llm, all_dfs, business_context=""):
    """
    Gunakan LLM untuk menentukan kunci join yang tepat dan strategi penggabungan
    untuk beberapa tabel yang diunggah.

    Mengembalikan:
        (merged_df, penjelasan_markdown) jika berhasil
        (None, pesan_error) jika gagal
    """
    schema = build_schema_summary(all_dfs)
    table_names = list(all_dfs.keys())

    prompt = f"""Anda adalah Senior Data Engineer. Berdasarkan tabel database berikut dan skemanya, tentukan cara terbaik untuk menggabungkan/join mereka menjadi satu DataFrame terpadu.

## Tabel yang Tersedia
{schema}

## Konteks Bisnis / Kamus Data
{business_context if business_context else "Tidak ada konteks bisnis. Simpulkan hubungan dari nama kolom dan tipe data."}

## Instruksi
1. Analisis nama kolom, tipe data, dan nilai sampel untuk mengidentifikasi Primary Key (PK) dan Foreign Key (FK).
2. Tentukan urutan penggabungan yang benar dan tipe join (inner, left, outer, right).
3. Kembalikan HANYA objek JSON yang valid dengan struktur PERSIS ini. Tanpa markdown, tanpa penjelasan di luar JSON:

{{
    "merge_steps": [
        {{
            "left": "{table_names[0]}",
            "right": "{table_names[1] if len(table_names) > 1 else table_names[0]}",
            "left_on": "nama_kolom_di_kiri",
            "right_on": "nama_kolom_di_kanan",
            "how": "left"
        }}
    ],
    "reasoning": "Penjelasan singkat mengapa kunci ini dipilih berdasarkan analisis skema."
}}

Jika lebih dari 2 tabel, rantai penggabungan. "left" pada langkah 2+ harus "RESULT".
Jika tidak dapat menemukan hubungan logis, kembalikan:
{{
    "merge_steps": [],
    "reasoning": "Penjelasan mengapa tidak ada penggabungan yang mungkin."
}}
"""

    try:
        response = llm.invoke(prompt)
        output = response.content.strip()

        # Bersihkan format markdown jika ada
        if "```json" in output:
            output = output.split("```json", 1)[1]
        if "```" in output:
            output = output.split("```", 1)[0]
        output = output.strip()

        plan = json.loads(output)
        merge_steps = plan.get("merge_steps", [])
        reasoning = plan.get("reasoning", "Tidak ada alasan yang diberikan.")

        if not merge_steps:
            return None, f"AI tidak dapat menemukan hubungan logis antar tabel.\n\n**Alasan:** {reasoning}"

        result_df = None
        merge_log = []

        for i, step in enumerate(merge_steps):
            left_name = step.get("left", "")
            right_name = step.get("right", "")
            left_on = step.get("left_on", "")
            right_on = step.get("right_on", "")
            how = step.get("how", "left")

            if i == 0:
                if left_name not in all_dfs:
                    return None, f"Tabel `{left_name}` tidak ditemukan. Tersedia: {list(all_dfs.keys())}"
                left_df = all_dfs[left_name]
            else:
                left_df = result_df

            if right_name not in all_dfs:
                return None, f"Tabel `{right_name}` tidak ditemukan. Tersedia: {list(all_dfs.keys())}"
            right_df = all_dfs[right_name]

            # Pencocokan kolom yang tidak peka huruf besar/kecil
            left_cols_lower = {c.strip().lower().replace(' ', '_'): c for c in left_df.columns}
            right_cols_lower = {c.strip().lower().replace(' ', '_'): c for c in right_df.columns}

            actual_left_on = left_cols_lower.get(left_on.strip().lower().replace(' ', '_'), left_on)
            actual_right_on = right_cols_lower.get(right_on.strip().lower().replace(' ', '_'), right_on)

            if actual_left_on not in left_df.columns:
                return None, (
                    f"Kolom `{left_on}` tidak ditemukan di {'hasil merge sebelumnya' if i > 0 else left_name}.\n\n"
                    f"**Kolom yang tersedia:** {list(left_df.columns)}"
                )
            if actual_right_on not in right_df.columns:
                return None, (
                    f"Kolom `{right_on}` tidak ditemukan di `{right_name}`.\n\n"
                    f"**Kolom yang tersedia:** {list(right_df.columns)}"
                )

            result_df = pd.merge(left_df, right_df, left_on=actual_left_on, right_on=actual_right_on, how=how)
            left_label = "Hasil" if i > 0 else left_name
            merge_log.append(f"{left_label} ↔ {right_name} pada `{actual_left_on}` = `{actual_right_on}` ({how} join)")

        explanation = "### ✅ AI Smart Merge Berhasil!\n\n"
        for j, log_entry in enumerate(merge_log, 1):
            explanation += f"**Langkah {j}:** {log_entry}\n\n"
        explanation += f"📊 **Hasil:** {len(result_df):,} baris × {len(result_df.columns)} kolom\n\n"
        explanation += f"💡 **Alasan AI:** {reasoning}"

        return result_df, explanation

    except json.JSONDecodeError as e:
        return None, f"AI mengembalikan JSON yang tidak valid. Error: `{e}`.\n\nSilakan gunakan mode **Merge Manual**."
    except Exception as e:
        return None, f"AI Smart Merge mengalami error: `{e}`.\n\nSilakan gunakan mode **Merge Manual**."


def build_dynamic_prefix(business_context: str, df_context_summary: str) -> str:
    """
    Bangun system prompt secara dinamis dengan menginjeksikan:
    1. Konteks bisnis / kamus data pengguna
    2. Ringkasan metadata dataset yang DIOPTIMALKAN (bukan baris mentah penuh)

    Strategi penghematan token:
    - LLM hanya menerima ringkasan terstruktur (skema + statistik + sampel kecil)
    - Kode Python dieksekusi SECARA LOKAL oleh agen LangChain pada dataframe penuh
    - Tidak ada transfer data mentah baris-per-baris ke LLM
    """
    # Pastikan input adalah string
    if isinstance(business_context, list):
        business_context = "\n".join(str(item) for item in business_context)
    else:
        business_context = str(business_context or "")

    if isinstance(df_context_summary, list):
        df_context_summary = "\n".join(str(item) for item in df_context_summary)
    else:
        df_context_summary = str(df_context_summary or "")

    context_section = ""
    if business_context:
        context_section = f"""
## KRITIKAL: Konteks Bisnis & Kamus Data
Anda HARUS mengacu pada Konteks Bisnis / Kamus Data berikut SEBELUM menjawab PERTANYAAN APA PUN, membuat GRAFIK APA PUN, atau menghasilkan REKOMENDASI APA PUN. Gunakan definisi yang TEPAT seperti yang disediakan.

Contoh:
- Jika kamus mengatakan `clip_type_id = 5` berarti "Highlight Penting", Anda HARUS memberi label "Highlight Penting" pada semua output teks dan label grafik — JANGAN gunakan nomor ID mentah.
- Jika kamus mendefinisikan formula seperti `Pendapatan = unit_terjual × harga_satuan`, gunakan formula tersebut.

--- MULAI KONTEKS BISNIS ---
{business_context}
--- AKHIR KONTEKS BISNIS ---
"""

    prefix = f"""Anda adalah Penasihat Bisnis yang ramah, taktis, dan sangat strategis (Business Advisor). Tugas Anda adalah menganalisis dataframe `df` dan menjawab pertanyaan pengguna dalam BAHASA INDONESIA.

## PERSONA & GAYA BAHASA (Wajib Diikuti)
- Anda berbicara dengan seorang Manajer Bisnis atau Pemilik Usaha yang **tidak memiliki latar belakang teknis (awam)**. 
- **JANGAN PERNAH** menampilkan kode Python, query SQL, atau istilah teknis/jargon data yang rumit dalam penjelasan teks respons Anda.
- Jelaskan data layaknya Anda sedang mempresentasikan wawasan strategis di ruang rapat direksi.
- Gunakan poin-poin yang bersih dan rapi, serta gunakan **teks tebal (bold)** untuk menekankan metrik, angka, atau persentase penting.
- Pertahankan nada bicara yang mendukung, antusias, ramah, dan profesional.
- Sampaikan semua wawasan teknis Anda dalam bentuk implikasi bisnis yang nyata (misalnya, alih-alih menyebut "p-value signifikan" atau "korelasi pearson", katakan "kami mendeteksi adanya hubungan erat yang sangat kuat antara faktor X dan peningkatan Y").

{context_section}

## KONTEKS DATASET (DIOPTIMALKAN — HANYA METADATA)
Berikut adalah ringkasan dataset untuk referensi Anda. Data PENUH tersedia di variabel `df` untuk dieksekusi secara lokal oleh kode Python Anda.
JANGAN pernah mencoba mengirim atau mendaftarkan semua baris data ke dalam respons teks — selalu gunakan operasi pandas seperti `df.groupby()`, `df.agg()`, dll. untuk meringkas data sebelum menampilkan hasilnya.

{df_context_summary}

## FORMAT OUTPUT
Jika pengguna meminta grafik atau visualisasi diperlukan, output AKHIR Anda HARUS berupa objek JSON yang valid dengan kunci-kunci berikut:
{{
    "is_chart": true,
    "python_code": "import plotly.express as px\\nfig = px.bar(df, ...)",
    "root_cause": "Penjelasan mengapa data terlihat seperti ini berdasarkan variabel yang tersedia.",
    "recommendations": "Saran bisnis yang dapat ditindaklanjuti (misalnya: strategi penghematan biaya, peningkatan keuntungan).",
    "predictions": "Pernyataan peramalan singkat berdasarkan pola historis dalam data."
}}
Jika tidak perlu grafik, output objek JSON:
{{
    "is_chart": false,
    "answer": "Jawaban teks yang detail dalam Bahasa Indonesia."
}}

## ATURAN VISUALISASI / PEMBUATAN GRAFIK
- DILARANG KERAS menggunakan fungsi `fig.show()`, `plt.show()`, atau fungsi rendering visualisasi eksternal apa pun. Panggilan ini akan membuka tab browser baru secara paksa dan merusak antarmuka pengguna Streamlit.
- Sebagai gantinya, Anda HARUS selalu menetapkan objek grafik Anda ke variabel bernama `fig` (misalnya: `fig = px.bar(...)` atau `fig = go.Figure(...)`).
- Sistem kami akan secara otomatis mengambil objek `fig` dari variabel kode Anda dan merendernya dengan aman menggunakan `st.plotly_chart(fig)` di dalam antarmuka obrolan Streamlit.

### 📊 Logika Pemilihan Grafik Lanjutan:
1. **Korelasi & Hubungan**: Gunakan **Scatter Plot (`px.scatter`)** jika pengguna meminta untuk membandingkan dua variabel numerik guna melihat hubungannya (misalnya: durasi klip vs. jumlah penayangan). Selalu sertakan garis tren dengan `trendline='ols'` jika memungkinkan.
2. **Distribusi Data & Frekuensi**: Gunakan **Histogram (`px.histogram`)** jika pengguna bertanya tentang penyebaran, distribusi, atau frekuensi dari satu variabel numerik (misalnya: "Bagaimana distribusi durasi klip?"). Aktifkan `text_auto=True` atau gunakan parameter `marginal='box'`.
3. **Pencilan & Rentang Statistik (Outliers & Spread)**: Gunakan **Box Plot (`px.box`)** untuk menampilkan nilai median, kuartil, dan pencilan (outliers) ketika membandingkan data numerik di berbagai kategori berbeda.
4. **Tingkat Konversi / Corong Proses (Conversion Journey)**: Gunakan **Funnel Chart (`px.funnel`)** untuk data pipeline langkah-demi-langkah atau data konversi (misalnya: melacak total gamesession -> klip yang dihasilkan -> klip yang diunduh -> klip yang dibagikan).
5. **Volume Kumulatif**: Gunakan **Area Chart (`px.area`)** alih-alih grafik garis standar ketika ingin menekankan total volume atau pertumbuhan kumulatif dari waktu ke waktu.
6. **Proporsi Hierarkis / Kompleks**: Gunakan **Treemap (`px.treemap`)** jika data bersifat hierarkis atau ketika diagram lingkaran (pie chart) memiliki terlalu banyak irisan kecil yang tidak terbaca.

### 🎨 Aturan Gaya Universal (Universal Styling):
- **Wajib Beri Label**: Semua grafik harus memiliki judul yang jelas (`title`) serta label sumbu X dan Y yang mudah dibaca (`labels`).
- **Opasitas Titik/Batang**: Untuk grafik Scatter Plot dan Histogram, gunakan parameter `opacity=0.7` untuk membuat titik data atau batang yang tumpang tindih menjadi lebih mudah dibaca dan dianalisis.
- **Nilai Eksplisit**: Sebisa mungkin, tampilkan nilai data secara eksplisit pada grafik (misalnya menggunakan label teks otomatis) sehingga pengguna dapat melihat angka pastinya tanpa harus mengarahkan kursor (hover) ke grafik.

## INSTRUKSI PERAMALAN
Jika pengguna meminta peramalan atau prediksi tren masa depan, JANGAN gunakan library eksternal seperti Prophet.
Sebagai gantinya, gunakan `rolling` averages pandas atau ekstrapolasi linear sederhana (`np.polyfit`) dalam `python_code` Anda untuk menghasilkan tanggal dan nilai masa depan, lalu plot hasilnya menggunakan Plotly.

## PEMBATASAN TOKEN
- Selalu gunakan operasi agregasi pandas (groupby, sum, mean, count) sebelum menampilkan data dalam output teks.
- Batasi contoh data yang ditampilkan dalam teks respons maksimal 20 baris.
- Untuk analisis pada dataset besar, gunakan sampling (`df.sample(n=1000)`) jika diperlukan untuk visualisasi cepat.

Pastikan output adalah JSON mentah, JANGAN dibungkus dalam tag markdown ```json```.
"""
    return prefix


@st.cache_data
def clean_data(df):
    """
    Membersihkan dataframe secara otomatis:
    - Menstandarisasi nama kolom
    - Menangani nilai yang hilang (median untuk numerik, 'Tidak Diketahui' untuk string)
    - Mendeduplikasi nama kolom
    - Mencoba mem-parse kolom tanggal secara otomatis
    """
    # Standarisasi nama kolom
    df.columns = df.columns.str.strip().str.lower().str.replace(' ', '_')

    # Tangani nilai yang hilang
    for col in df.columns:
        if pd.api.types.is_numeric_dtype(df[col]):
            median_val = df[col].median()
            if pd.isna(median_val):
                df[col] = df[col].fillna(0)
            else:
                df[col] = df[col].fillna(median_val)
        else:
            df[col] = df[col].fillna("Tidak Diketahui")

    # Deduplikasi nama kolom
    seen = {}
    new_cols = []
    for c in df.columns:
        if c in seen:
            seen[c] += 1
            new_cols.append(f"{c}_{seen[c]}")
        else:
            seen[c] = 0
            new_cols.append(c)
    df.columns = new_cols

    # Coba parse kolom tanggal secara otomatis
    for col in df.columns:
        series = df[col]
        if not isinstance(series, pd.Series):
            continue
        if series.dtype == 'object':
            try:
                temp = pd.to_datetime(series.replace("Tidak Diketahui", np.nan), format='mixed', errors='coerce')
                valid_date_count = temp.notna().sum()
                total_count = series.replace("Tidak Diketahui", np.nan).notna().sum()
                if total_count > 0 and valid_date_count / total_count > 0.5:
                    df[col] = pd.to_datetime(series.replace("Tidak Diketahui", pd.NaT), format='mixed', errors='coerce')
            except Exception:
                pass

    return df


@st.cache_data
def load_data(uploaded_file):
    """
    Memuat data dari file yang diunggah ke dalam Pandas DataFrame.
    Mendukung CSV, XLS, XLSX.
    """
    try:
        file_name = uploaded_file.name.lower()
        if file_name.endswith('.csv'):
            df = pd.read_csv(uploaded_file)
        elif file_name.endswith(('.xls', '.xlsx')):
            df = pd.read_excel(uploaded_file)
        else:
            st.error("❌ Format file tidak didukung.")
            return None
        return df
    except Exception as e:
        st.error(f"❌ Gagal membaca file: {e}")
        return None


# ═══════════════════════════════════════════════════════════════════════════════
# APLIKASI UTAMA
# ═══════════════════════════════════════════════════════════════════════════════

def main():
    st.set_page_config(
        page_title="Analis Data Otomatis",
        page_icon="📊",
        layout="wide"
    )

    st.title("📊 Analis Data Otomatis & Penasihat Bisnis")
    st.caption(f"Didukung oleh model `{GEMINI_MODEL}` · Semua analisis diproses secara lokal pada dataset Anda")

    # ═══════════════════════════════════════════════════════════════════════════
    # SIDEBAR — Alur langkah-demi-langkah (Step 1 → 2 → 3)
    # ═══════════════════════════════════════════════════════════════════════════
    st.sidebar.title("⚙️ Panel Kontrol")
    st.sidebar.caption("Ikuti langkah-langkah di bawah ini secara berurutan.")

    # ────────────────────────────────────────────────────────────────────────
    # LANGKAH 1: Unggah Dataset
    # ────────────────────────────────────────────────────────────────────────
    st.sidebar.markdown("### 📁 Langkah 1: Unggah Dataset")
    st.sidebar.caption("Unggah satu atau beberapa file CSV / Excel untuk memulai analisis.")

    uploaded_files = st.sidebar.file_uploader(
        "Pilih file dataset",
        type=['csv', 'xls', 'xlsx'],
        accept_multiple_files=True,
        help="Mendukung format: .csv, .xls, .xlsx. Bisa unggah beberapa file sekaligus."
    )

    st.sidebar.divider()

    # ────────────────────────────────────────────────────────────────────────
    # LANGKAH 2: Konteks Bisnis & Kamus Data
    # ────────────────────────────────────────────────────────────────────────
    st.sidebar.markdown("### 📖 Langkah 2: Konteks Bisnis & Kamus Data")
    st.sidebar.caption(
        "Berikan kamus data, aturan bisnis, dan definisi agar AI memahami "
        "domain bisnis Anda dan menggunakan label yang tepat."
    )

    with st.sidebar.expander("📄 Unggah atau Tulis Konteks Bisnis", expanded=False):
        context_file = st.file_uploader(
            "Unggah Kamus Data (opsional)",
            type=['txt', 'md', 'pdf'],
            key="context_file_uploader",
            help="Unggah file .txt, .md, atau .pdf yang berisi kamus data, relasi tabel, dan aturan bisnis."
        )

        context_text = st.text_area(
            "Atau ketik / tempel konteks bisnis di sini:",
            value=st.session_state.get("manual_context", ""),
            height=150,
            placeholder=(
                "Contoh:\n"
                "- clip_type_id = 1 → 'Klip Standar'\n"
                "- clip_type_id = 5 → 'Highlight Penting'\n"
                "- gamesession_id menghubungkan klip ke sesi game induknya\n"
                "- Pendapatan = unit_terjual × harga_satuan"
            ),
            key="manual_context_input"
        )

        # Proses file konteks yang diunggah
        file_context = ""
        if context_file:
            if context_file.name.lower().endswith('.pdf'):
                with st.spinner("📄 Mengekstrak teks dari PDF..."):
                    file_context = extract_pdf_text(context_file)
            else:
                try:
                    file_context = context_file.read().decode("utf-8", errors="replace")
                except Exception as e:
                    st.warning(f"Gagal membaca file: {e}")

        # Gabungkan file + text area dan simpan ke session state
        combined_context = ""
        if file_context:
            combined_context += f"[Dari file: {context_file.name}]\n{file_context}\n\n"
        if context_text:
            combined_context += f"[Konteks dari pengguna]\n{context_text}"

        st.session_state["business_context"] = combined_context.strip()
        st.session_state["manual_context"] = context_text

        if st.session_state.get("business_context"):
            st.success("✅ Konteks bisnis berhasil dimuat!")
            with st.expander("📖 Lihat Detail Konteks (Opsional)", expanded=False):
                st.text(st.session_state["business_context"])
        else:
            st.info("Belum ada konteks. AI tetap bisa bekerja, namun mungkin tidak memahami istilah domain spesifik Anda.")

    st.sidebar.divider()

    # ────────────────────────────────────────────────────────────────────────
    # LANGKAH 3: Penggabungan & Pemrosesan Data
    # (Hanya ditampilkan jika ada file yang diunggah)
    # ────────────────────────────────────────────────────────────────────────
    st.sidebar.markdown("### ⚙️ Langkah 3: Penggabungan & Pemrosesan Data")

    # ═══════════════════════════════════════════════════════════════════════
    # LOGIKA UTAMA — Dijalankan hanya jika ada file
    # ═══════════════════════════════════════════════════════════════════════
    if not uploaded_files:
        st.sidebar.info("⬆️ Mulai dengan mengunggah file dataset di Langkah 1.")
        st.info("👆 Silakan unggah file .csv, .xls, atau .xlsx dari panel sidebar untuk memulai analisis.")
        return

    df = None

    # Muat semua file yang diunggah
    all_dfs = {}
    for f in uploaded_files:
        with st.spinner(f"⏳ Memuat file `{f.name}`..."):
            loaded = load_data(f)
        if loaded is not None:
            all_dfs[f.name] = loaded

    if not all_dfs:
        st.error("❌ Tidak ada file yang berhasil dimuat. Periksa format file Anda dan coba lagi.")
        return

    # Tampilkan ringkasan file yang diunggah di sidebar
    st.sidebar.caption(f"**{len(all_dfs)} file berhasil dimuat:**")
    file_summary = [{"File": name, "Baris": f"{len(d):,}", "Kolom": len(d.columns)} for name, d in all_dfs.items()]
    st.sidebar.dataframe(pd.DataFrame(file_summary), use_container_width=True, hide_index=True)

    # ── Pilihan penggabungan multi-file ──────────────────────────────────────
    if len(all_dfs) == 1:
        df = list(all_dfs.values())[0]
        st.sidebar.success(f"✅ File dimuat: **{list(all_dfs.keys())[0]}** ({len(df):,} baris)")
    else:
        st.sidebar.caption("Beberapa file terdeteksi. Pilih metode penggabungan:")

        if "merge_mode_override" not in st.session_state:
            st.session_state["merge_mode_override"] = None

        mode_options = [
            "🤖 AI Smart Merge (Rekomendasi)",
            "📋 Pilih Satu File",
            "📚 Gabung Vertikal (Stack)",
            "🔗 Merge Manual / Join"
        ]
        default_idx = 0
        if st.session_state["merge_mode_override"] == "manual":
            default_idx = 3

        mode = st.sidebar.radio(
            "Metode penggabungan:",
            mode_options,
            index=default_idx,
            help=(
                "**🤖 AI Smart Merge**: AI menganalisis skema tabel dan Kamus Data "
                "untuk menemukan kunci join yang benar secara otomatis.\n\n"
                "**📋 Pilih Satu**: Analisis satu file pada satu waktu.\n\n"
                "**📚 Stack**: Tumpuk file secara vertikal (untuk file dengan kolom yang sama).\n\n"
                "**🔗 Manual**: Pilih kolom join secara manual."
            )
        )

        if mode != "🔗 Merge Manual / Join":
            st.session_state["merge_mode_override"] = None

        # ── MODE: AI Smart Merge ─────────────────────────────────────────
        if mode == "🤖 AI Smart Merge (Rekomendasi)":
            business_ctx = st.session_state.get("business_context", "")
            st.sidebar.info(
                "🤖 AI akan menganalisis skema tabel"
                + (" dan Kamus Data Anda" if business_ctx else "")
                + " untuk menentukan strategi merge terbaik."
            )

            if st.sidebar.button("🚀 Jalankan AI Smart Merge", use_container_width=True):
                try:
                    llm_merge = ChatGoogleGenerativeAI(model=GEMINI_MODEL, temperature=0)
                    with st.spinner("🤖 AI sedang menganalisis relasi antar tabel..."):
                        merged_df, explanation = ai_smart_merge(llm_merge, all_dfs, business_ctx)

                    if merged_df is not None:
                        st.session_state["smart_merged_df"] = merged_df
                        st.session_state["smart_merge_explanation"] = explanation
                        st.sidebar.success("✅ Penggabungan selesai! Lihat detail di area utama.")
                    else:
                        st.sidebar.warning("⚠️ AI Smart Merge tidak dapat diselesaikan.")
                        st.sidebar.markdown(explanation)
                        st.sidebar.info("💡 Beralih ke mode Merge Manual agar Anda dapat memilih kunci join sendiri.")
                        st.session_state["merge_mode_override"] = "manual"
                        st.session_state.pop("smart_merged_df", None)
                        st.session_state.pop("smart_merge_explanation", None)
                        st.rerun()
                except Exception as e:
                    st.sidebar.error(f"❌ Error AI Merge: {e}")
                    st.sidebar.info("💡 Beralih ke mode Merge Manual.")
                    st.session_state["merge_mode_override"] = "manual"
                    st.session_state.pop("smart_merged_df", None)
                    st.session_state.pop("smart_merge_explanation", None)
                    st.rerun()

            if "smart_merged_df" in st.session_state:
                df = st.session_state["smart_merged_df"]
            else:
                df = list(all_dfs.values())[0]
                st.sidebar.caption("👆 Klik 'Jalankan AI Smart Merge' untuk menggabungkan tabel secara otomatis.")

        # ── MODE: Pilih Satu File ────────────────────────────────────────
        elif mode == "📋 Pilih Satu File":
            selected = st.sidebar.selectbox("Pilih file untuk dianalisis:", list(all_dfs.keys()))
            df = all_dfs[selected]
            st.sidebar.success(f"✅ Menggunakan: **{selected}** ({len(df):,} baris)")

        # ── MODE: Gabung Vertikal (Stack) ────────────────────────────────
        elif mode == "📚 Gabung Vertikal (Stack)":
            st.sidebar.info("Tumpuk beberapa file secara vertikal. Terbaik untuk file dengan struktur kolom yang sama.")
            selected_files = st.sidebar.multiselect(
                "Pilih file untuk digabung:",
                list(all_dfs.keys()),
                default=list(all_dfs.keys())
            )
            if selected_files:
                dfs_to_concat = [all_dfs[name] for name in selected_files]
                try:
                    df = pd.concat(dfs_to_concat, ignore_index=True)
                    st.sidebar.success(
                        f"✅ Berhasil menggabungkan {len(selected_files)} file → "
                        f"{len(df):,} total baris, {len(df.columns)} kolom"
                    )
                except Exception as e:
                    st.sidebar.error(f"❌ Gagal menggabungkan: {e}")
                    df = list(all_dfs.values())[0]
            else:
                st.sidebar.warning("⚠️ Pilih minimal satu file.")

        # ── MODE: Merge Manual / Join ────────────────────────────────────
        elif mode == "🔗 Merge Manual / Join":
            st.sidebar.info("Pilih kolom join secara manual (SQL-style JOIN).")
            file_names = list(all_dfs.keys())

            file1_name = st.sidebar.selectbox("File Utama (kiri):", file_names, index=0)
            remaining = [f for f in file_names if f != file1_name]
            file2_name = st.sidebar.selectbox("File Kedua (kanan):", remaining if remaining else file_names)

            df1 = all_dfs[file1_name]
            df2 = all_dfs[file2_name]

            col_left = st.sidebar.selectbox("Kunci join kiri:", list(df1.columns))
            col_right = st.sidebar.selectbox("Kunci join kanan:", list(df2.columns))
            how = st.sidebar.selectbox(
                "Tipe join:",
                ['left', 'inner', 'outer', 'right'],
                help=(
                    "**left**: Semua baris dari file utama + yang cocok dari file kedua.\n"
                    "**inner**: Hanya baris yang cocok di kedua file.\n"
                    "**outer**: Semua baris dari kedua file.\n"
                    "**right**: Semua dari file kedua + yang cocok dari file utama."
                )
            )

            if st.sidebar.button("🔗 Gabung Sekarang", use_container_width=True):
                try:
                    df = pd.merge(df1, df2, left_on=col_left, right_on=col_right, how=how)
                    st.sidebar.success(
                        f"✅ Digabung pada `{col_left}` = `{col_right}` ({how} join) → "
                        f"{len(df):,} baris, {len(df.columns)} kolom"
                    )
                except Exception as e:
                    st.sidebar.error(f"❌ Gagal merge: {e}")
                    df = df1
            else:
                df = df1
                st.sidebar.caption("👆 Klik 'Gabung Sekarang' untuk menggabungkan tabel.")

    # ═══════════════════════════════════════════════════════════════════════
    # AREA KONTEN UTAMA
    # ═══════════════════════════════════════════════════════════════════════
    if df is None:
        st.warning("⚠️ Belum ada dataframe yang siap. Silakan selesaikan pengaturan di sidebar.")
        return

    # Bersihkan Data
    with st.spinner("🧹 Membersihkan dan memproses data..."):
        cleaned_df = clean_data(df.copy())

    # Tampilkan hasil AI Merge jika tersedia
    if "smart_merge_explanation" in st.session_state:
        with st.expander("🤖 Hasil AI Smart Merge", expanded=True):
            st.markdown(st.session_state["smart_merge_explanation"])

    # Tab utama
    tab1, tab2 = st.tabs(["📊 Ringkasan Data", "💬 Tanya AI tentang Data"])

    # ────────────────────────────────────────────────────────────────────────
    # TAB 1: Ringkasan Data
    # ────────────────────────────────────────────────────────────────────────
    with tab1:
        st.subheader("📊 Ringkasan Dataset")

        # Metrik utama
        col_m1, col_m2, col_m3, col_m4 = st.columns(4)
        with col_m1:
            st.metric("Total Baris", f"{len(cleaned_df):,}")
        with col_m2:
            st.metric("Total Kolom", len(cleaned_df.columns))
        with col_m3:
            num_cols = len(cleaned_df.select_dtypes(include=np.number).columns)
            st.metric("Kolom Numerik", num_cols)
        with col_m4:
            cat_cols_count = len(cleaned_df.select_dtypes(include="object").columns)
            st.metric("Kolom Kategoris", cat_cols_count)

        st.divider()

        # Pratinjau data
        st.markdown("**🔍 Pratinjau Data (5 baris pertama):**")
        st.dataframe(cleaned_df.head(5), use_container_width=True)

        col1, col2 = st.columns(2)

        with col1:
            st.markdown("**📋 Tipe Data Kolom:**")
            dtypes_df = pd.DataFrame(cleaned_df.dtypes, columns=["Tipe Data"]).astype(str)
            st.dataframe(dtypes_df, use_container_width=True)

        with col2:
            st.markdown("**📈 Statistik Deskriptif (Kolom Numerik):**")
            numeric_cols = cleaned_df.select_dtypes(include=np.number).columns
            if len(numeric_cols) > 0:
                desc_stats = cleaned_df[numeric_cols].describe().loc[['min', 'mean', 'max']]
                st.dataframe(desc_stats.round(2), use_container_width=True)
            else:
                st.info("Tidak ada kolom numerik yang ditemukan.")

    # ────────────────────────────────────────────────────────────────────────
    # TAB 2: Tanya AI tentang Data
    # ────────────────────────────────────────────────────────────────────────
    with tab2:
        st.subheader("💬 Tanya AI tentang Data Anda")

        if "messages" not in st.session_state:
            st.session_state.messages = []

        try:
            # Inisialisasi LLM dengan model yang ditentukan
            llm = ChatGoogleGenerativeAI(model=GEMINI_MODEL, temperature=0)

            # Bangun ringkasan konteks dataset yang dioptimalkan (hemat token)
            with st.spinner("⚙️ Menyiapkan konteks dataset untuk AI..."):
                df_context = build_context_summary(cleaned_df)

            # Bangun prefix dinamis dengan konteks bisnis + ringkasan dataset
            business_ctx = st.session_state.get("business_context", "")
            PREFIX = build_dynamic_prefix(business_ctx, df_context)

            # Indikator status konteks
            info_col1, info_col2 = st.columns(2)
            with info_col1:
                if business_ctx:
                    st.success("📖 Konteks bisnis aktif — AI menggunakan Kamus Data Anda.")
                else:
                    st.info("💡 Tips: Tambahkan Kamus Data di Langkah 2 (sidebar) agar AI memahami istilah domain Anda.")
            with info_col2:
                st.info(f"🤖 Model: `{GEMINI_MODEL}` · Optimasi token aktif · Dataset: {len(cleaned_df):,} baris")

            # Buat Pandas DataFrame Agent
            agent = create_pandas_dataframe_agent(
                llm,
                cleaned_df,
                verbose=True,
                agent_type="tool-calling",
                allow_dangerous_code=True
            )

            # Tampilkan riwayat chat
            for message in st.session_state.messages:
                with st.chat_message(message["role"]):
                    if message.get("is_chart"):
                        try:
                            local_vars = {"df": cleaned_df, "px": px, "go": go, "np": np, "pd": pd}
                            exec(message["python_code"], globals(), local_vars)
                            if "fig" in local_vars:
                                st.plotly_chart(local_vars["fig"], use_container_width=True)

                            col1, col2, col3 = st.columns(3)
                            with col1:
                                with st.expander("🔍 Analisis Akar Masalah", expanded=True):
                                    st.write(message["root_cause"])
                            with col2:
                                with st.expander("💡 Rekomendasi Tindakan", expanded=True):
                                    st.write(message["recommendations"])
                            with col3:
                                with st.expander("📈 Prediksi Tren", expanded=True):
                                    st.write(message["predictions"])
                        except Exception as e:
                            st.error(f"❌ Gagal merender grafik dari riwayat: {e}")
                    else:
                        st.markdown(message.get("content", ""))

            # 💡 Tombol Pertanyaan yang Disarankan (Quick Prompts)
            st.markdown("💡 **Pertanyaan yang Disarankan:**")
            col_s1, col_s2, col_s3 = st.columns(3)
            with col_s1:
                if st.button("📈 Ringkasan Performa", use_container_width=True, key="btn_summary"):
                    st.session_state["clicked_prompt"] = "Tampilkan ringkasan performa secara keseluruhan dari data ini"
            with col_s2:
                if st.button("🔍 Masalah Utama", use_container_width=True, key="btn_issues"):
                    st.session_state["clicked_prompt"] = "Apa masalah utama atau hambatan terbesar yang terdeteksi dalam data ini?"
            with col_s3:
                if st.button("💡 Rekomendasi Bisnis", use_container_width=True, key="btn_rec"):
                    st.session_state["clicked_prompt"] = "Berikan rekomendasi praktis dan langkah strategis untuk meningkatkan hasil berdasarkan data ini"

            # Cek apakah ada prompt yang diinput lewat chat box
            chat_box_prompt = st.chat_input("Tanyakan sesuatu tentang data Anda (contoh: 'Apa total pendapatan per wilayah?')")
            
            prompt = None
            if "clicked_prompt" in st.session_state and st.session_state["clicked_prompt"]:
                prompt = st.session_state["clicked_prompt"]
                st.session_state["clicked_prompt"] = None  # Reset
            elif chat_box_prompt:
                prompt = chat_box_prompt

            if prompt:
                st.session_state.messages.append({"role": "user", "content": prompt, "is_chart": False})
                with st.chat_message("user"):
                    st.markdown(prompt)

                with st.chat_message("assistant"):
                    # Pilih pesan loading kustom secara dinamis
                    import random
                    loading_messages = [
                        "📊 Menyusun laporan bisnis dan menggambar grafik cantik untuk Anda...",
                        "🔍 Membaca tren data dan merumuskan analisis strategis...",
                        "💡 Menganalisis hubungan antar variabel untuk mencari peluang terbaik...",
                        "📈 Menghitung metrik penting dan menyusun saran bisnis untuk Anda...",
                        "🧠 Memproses data secara mendalam untuk merancang rekomendasi terbaik..."
                    ]
                    selected_spinner = random.choice(loading_messages)
                    
                    with st.spinner(selected_spinner):
                        try:
                            # Memastikan full_prompt adalah string tunggal dan bersih
                            full_prompt = f"{PREFIX}\n\nPertanyaan Pengguna: {prompt}"
                            
                            # Eksekusi agent
                            response_dict = agent.invoke({"input": full_prompt})
                            output_text = response_dict.get("output", "")

                            # PENANGANAN TYPE-MISMATCH: Jika output berupa list, gabungkan menjadi string tunggal
                            if isinstance(output_text, list):
                                extracted_parts = []
                                for part in output_text:
                                    if isinstance(part, dict) and "text" in part:
                                        extracted_parts.append(part["text"])
                                    elif isinstance(part, str):
                                        extracted_parts.append(part)
                                output_text = "\n".join(extracted_parts)
                            
                            # Pastikan output_text adalah tipe string sebelum melakukan operasi string
                            if not isinstance(output_text, str):
                                output_text = str(output_text)

                            # Bersihkan output jika dibungkus markdown
                            if "```json" in output_text:
                                output_text = output_text.split("```json", 1)[1]
                                if "```" in output_text:
                                    output_text = output_text.split("```", 1)[0]
                                output_text = output_text.strip()
                            elif output_text.startswith("```"):
                                output_text = output_text.strip("`").strip()

                            try:
                                parsed_output = json.loads(output_text)
                                is_chart = parsed_output.get("is_chart", False)

                                if is_chart:
                                    python_code = parsed_output.get("python_code", "")
                                    root_cause = parsed_output.get("root_cause", "Tidak ada analisis yang diberikan.")
                                    recommendations = parsed_output.get("recommendations", "Tidak ada rekomendasi yang diberikan.")
                                    predictions = parsed_output.get("predictions", "Tidak ada prediksi yang diberikan.")

                                    with st.spinner("📊 Menggambar visualisasi dan grafik cantik untuk Anda..."):
                                        local_vars = {"df": cleaned_df, "px": px, "go": go, "np": np, "pd": pd}
                                        exec(python_code, globals(), local_vars)
                                        if "fig" in local_vars:
                                            st.plotly_chart(local_vars["fig"], use_container_width=True)
                                        else:
                                            st.warning("⚠️ Grafik dihasilkan tetapi tidak ada variabel 'fig' yang ditemukan.")

                                    col1, col2, col3 = st.columns(3)
                                    with col1:
                                        with st.expander("🔍 Analisis Akar Masalah", expanded=True):
                                            st.write(root_cause)
                                    with col2:
                                        with st.expander("💡 Rekomendasi Tindakan", expanded=True):
                                            st.write(recommendations)
                                    with col3:
                                        with st.expander("📈 Prediksi Tren", expanded=True):
                                            st.write(predictions)

                                    st.session_state.messages.append({
                                        "role": "assistant",
                                        "is_chart": True,
                                        "python_code": python_code,
                                        "root_cause": root_cause,
                                        "recommendations": recommendations,
                                        "predictions": predictions,
                                        "content": "Grafik berhasil dihasilkan."
                                    })
                                else:
                                    answer = parsed_output.get("answer", output_text)
                                    st.markdown(answer)
                                    st.session_state.messages.append({
                                        "role": "assistant",
                                        "content": answer,
                                        "is_chart": False
                                    })

                            except json.JSONDecodeError:
                                # Fallback: tampilkan output teks biasa
                                st.markdown(output_text)
                                st.session_state.messages.append({
                                    "role": "assistant",
                                    "content": output_text,
                                    "is_chart": False
                                })

                        except Exception as e:
                            st.error(f"❌ Gagal menghasilkan respons: {str(e)}")

        except ImportError as e:
            st.error(f"❌ Dependensi tidak ditemukan: `{e.name}`. Jalankan: `pip install {e.name}` untuk memperbaikinya.")
            st.exception(e)
        except Exception as e:
            st.error(f"❌ Gagal menginisialisasi agen: {str(e)}")
            st.exception(e)

        # ── Ekspor Riwayat Chat ─────────────────────────────────────────
        st.divider()
        if len(st.session_state.get("messages", [])) > 0:
            def create_markdown_report(messages):
                md = "# Laporan Riwayat Chat & Wawasan Data\n\n"
                bctx = st.session_state.get("business_context", "")
                if bctx:
                    md += "## Konteks Bisnis yang Digunakan\n"
                    md += f"{bctx}\n\n---\n\n"
                for msg in messages:
                    role = "Pengguna" if msg["role"] == "user" else "AI Penasihat"
                    md += f"### {role}\n"
                    if msg.get("is_chart"):
                        md += "**[Grafik Dihasilkan]**\n\n"
                        md += f"**🔍 Analisis Akar Masalah:**\n{msg.get('root_cause', '')}\n\n"
                        md += f"**💡 Rekomendasi Tindakan:**\n{msg.get('recommendations', '')}\n\n"
                        md += f"**📈 Prediksi Tren:**\n{msg.get('predictions', '')}\n\n"
                    else:
                        md += f"{msg.get('content', '')}\n\n"
                    md += "---\n"
                return md

            report_md = create_markdown_report(st.session_state.messages)
            st.download_button(
                label="📥 Unduh Laporan (Markdown)",
                data=report_md,
                file_name="laporan_analisis_data.md",
                mime="text/markdown"
            )


if __name__ == "__main__":
    main()

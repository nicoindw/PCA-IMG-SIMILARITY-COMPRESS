import streamlit as st
import cv2
import numpy as np
import matplotlib.pyplot as plt

# ==========================================
# KONFIGURASI HALAMAN STREAMLIT
# ==========================================
st.set_page_config(page_title="PCA Image Processing", layout="wide")

# ==========================================
# FUNGSI BANTUAN (HELPER FUNCTIONS)
# ==========================================
def load_uploaded_image(uploaded_file, color_mode="RGB"):
    """Mengonversi file upload Streamlit menjadi format OpenCV"""
    file_bytes = np.asarray(bytearray(uploaded_file.read()), dtype=np.uint8)
    img = cv2.imdecode(file_bytes, 1)
    if color_mode == "RGB":
        return cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
    elif color_mode == "GRAY":
        return cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    return img

def resize_for_safety(image, max_size=500):
    """Mengecilkan gambar jika terlalu besar agar Streamlit tidak crash"""
    h, w = image.shape[:2]
    if h > max_size or w > max_size:
        ratio = max_size / max(h, w)
        new_size = (int(w * ratio), int(h * ratio))
        return cv2.resize(image, new_size)
    return image

def pca_compress_gray(image, k, sort_type="asc"):
    mean = np.mean(image, axis=0)
    centered = image - mean
    cov_matrix = np.cov(centered, rowvar=False)
    eigenvalues, eigenvectors = np.linalg.eigh(cov_matrix)

    if sort_type == "asc":
        idx = np.argsort(eigenvalues)
    else: # desc
        idx = np.argsort(eigenvalues)[::-1]
        
    eigenvalues = eigenvalues[idx]
    eigenvectors = eigenvectors[:, idx]

    if sort_type == "asc":
        principal_components = eigenvectors[:, -k:]
    else:
        principal_components = eigenvectors[:, :k]

    projected = np.dot(centered, principal_components)
    reconstructed = np.dot(projected, principal_components.T) + mean
    return reconstructed, eigenvalues

def pca_channel(channel, k, sort_type="asc"):
    mean = np.mean(channel, axis=0)
    centered = channel - mean
    cov_matrix = np.cov(centered, rowvar=False)
    eigenvalues, eigenvectors = np.linalg.eigh(cov_matrix)

    if sort_type == "asc":
        idx = np.argsort(eigenvalues)
    else: # desc
        idx = np.argsort(eigenvalues)[::-1]
        
    eigenvalues = eigenvalues[idx]
    eigenvectors = eigenvectors[:, idx]

    if sort_type == "asc":
        principal_components = eigenvectors[:, -k:]
    else:
        principal_components = eigenvectors[:, :k]

    projected = np.dot(centered, principal_components)
    reconstructed = np.dot(projected, principal_components.T) + mean
    return reconstructed, eigenvalues


# ==========================================
# ANTARMUKA UTAMA (SIDEBAR & MENU)
# ==========================================
st.title("Aplikasi Pemrosesan Gambar & PCA")
st.markdown("Pilih eksperimen melalui menu di sebelah kiri.")

menu = [
    "1. Kemiripan Gambar (Absolute Difference)", 
    "2. Kompresi PCA (Grayscale)", 
    "3. Kompresi PCA (RGB)", 
    "4. PCA RGB + Varians Kumulatif"
]
choice = st.sidebar.selectbox("Pilih Eksperimen:", menu)

# ---------------------------------------------------------
# MENU 1: KEMIRIPAN GAMBAR
# ---------------------------------------------------------
if choice == "1. Kemiripan Gambar (Absolute Difference)":
    st.header("Perbandingan Kemiripan Dua Gambar")
    
    col1, col2 = st.columns(2)
    with col1:
        file1 = st.file_uploader("Unggah Gambar 1", type=["jpg", "jpeg", "png"])
    with col2:
        file2 = st.file_uploader("Unggah Gambar 2", type=["jpg", "jpeg", "png"])

    if file1 and file2:
        gray1 = load_uploaded_image(file1, "GRAY")
        gray2 = load_uploaded_image(file2, "GRAY")

        # Samakan ukuran gambar untuk perbandingan piksel langsung
        gray1 = cv2.resize(gray1, (300, 300))
        gray2 = cv2.resize(gray2, (300, 300))

        # Hitung perbedaan
        diff = cv2.absdiff(gray1, gray2)
        score = np.mean(diff)
        similarity = max(0, 100 - score)

        st.subheader("Hasil Analisis Kemiripan")
        col_metric1, col_metric2 = st.columns(2)
        col_metric1.metric("Difference Score (Skor Perbedaan)", round(score, 2))
        col_metric2.metric("Similarity (Tingkat Kemiripan)", f"{round(similarity, 2)} %")

        col_img1, col_img2, col_img3 = st.columns(3)
        with col_img1:
            st.image(gray1, caption="Gambar 1 (Grayscale)", use_container_width=True)
        with col_img2:
            st.image(gray2, caption="Gambar 2 (Grayscale)", use_container_width=True)
        with col_img3:
            st.image(diff, caption="Area Perbedaan (Absdiff)", use_container_width=True)

# ---------------------------------------------------------
# MENU 2: KOMPRESI PCA (GRAYSCALE)
# ---------------------------------------------------------
elif choice == "2. Kompresi PCA (Grayscale)":
    st.header("Kompresi Gambar Grayscale dengan PCA")
    
    file = st.file_uploader("Unggah Gambar", type=["jpg", "jpeg", "png"])
    if file:
        img = load_uploaded_image(file, "GRAY")
        img = resize_for_safety(img) # Pengaman ukuran file
        st.image(img, caption="Original Image (Grayscale)", width=400)
        
        k_values = [10, 30, 60, 100]
        original_size = img.size
        
        st.subheader("Hasil Rekonstruksi & Analisis Ukuran")
        cols = st.columns(4)
        
        for i, k in enumerate(k_values):
            compressed, eigvals = pca_compress_gray(img, k, sort_type="asc")
            
            # --- Perbaikan: Konversi ke uint8 agar gambar muncul ---
            compressed = np.clip(compressed, 0, 255).astype(np.uint8)
            
            compressed_size = img.shape[0] * k + k * img.shape[1]
            ratio = compressed_size / original_size
            
            with cols[i]:
                st.image(compressed, caption=f"K = {k}", use_container_width=True)
                st.write(f"**Ukuran:** {compressed_size}")
                st.write(f"**Rasio:** {round(ratio, 2)}")
                
        st.subheader("Distribusi Eigenvalue (Ascending)")
        fig, ax = plt.subplots(figsize=(8, 4))
        ax.plot(eigvals, marker='o', markersize=3)
        ax.set_title("Eigenvalue Distribution")
        ax.set_xlabel("Index")
        ax.set_ylabel("Eigenvalue")
        ax.grid(True)
        st.pyplot(fig)

# ---------------------------------------------------------
# MENU 3: KOMPRESI PCA (RGB)
# ---------------------------------------------------------
elif choice == "3. Kompresi PCA (RGB)":
    st.header("Kompresi Gambar Berwarna (RGB) dengan PCA")
    
    file = st.file_uploader("Unggah Gambar Berwarna", type=["jpg", "jpeg", "png"])
    if file:
        img = load_uploaded_image(file, "RGB")
        img = resize_for_safety(img) # Pengaman ukuran file
        st.image(img, caption="Original Image", width=400)
        
        R, G, B = img[:, :, 0], img[:, :, 1], img[:, :, 2]
        k_values = [10, 30, 60, 100]
        original_size = img.size
        
        st.subheader("Hasil Rekonstruksi & Analisis Ukuran")
        cols = st.columns(4)
        
        for i, k in enumerate(k_values):
            R_comp, eigvals = pca_channel(R, k, sort_type="asc")
            G_comp, _ = pca_channel(G, k, sort_type="asc")
            B_comp, _ = pca_channel(B, k, sort_type="asc")
            
            # Gabungkan channel RGB dan konversi ke uint8
            compressed = np.stack((R_comp, G_comp, B_comp), axis=2)
            compressed = np.clip(compressed, 0, 255).astype(np.uint8)
            
            compressed_size = img.shape[0] * k * 3 + k * img.shape[1] * 3
            ratio = compressed_size / original_size
            
            with cols[i]:
                st.image(compressed, caption=f"K = {k}", use_container_width=True)
                st.write(f"**Ukuran:** {compressed_size}")
                st.write(f"**Rasio:** {round(ratio, 2)}")

        st.subheader("Distribusi Eigenvalue (Ascending)")
        fig, ax = plt.subplots(figsize=(8, 4))
        ax.plot(eigvals, marker='o', markersize=3)
        ax.grid(True)
        st.pyplot(fig)

# ---------------------------------------------------------
# MENU 4: PCA RGB + VARIANS KUMULATIF
# ---------------------------------------------------------
elif choice == "4. PCA RGB + Varians Kumulatif":
    st.header("PCA RGB + Analisis Cumulative Variance")
    
    file = st.file_uploader("Unggah Gambar Berwarna", type=["jpg", "jpeg", "png"])
    if file:
        img = load_uploaded_image(file, "RGB")
        img = resize_for_safety(img) # Pengaman ukuran file
        st.image(img, caption="Original Image", width=400)
        
        R, G, B = img[:, :, 0], img[:, :, 1], img[:, :, 2]
        k_values = [10, 30, 60, 100]
        
        st.subheader("Hasil Rekonstruksi")
        cols = st.columns(4)
        
        final_eigvals = None 
        final_cumvar = None
        
        for i, k in enumerate(k_values):
            # Sort descending untuk varians kumulatif yang akurat
            R_comp, eigvals = pca_channel(R, k, sort_type="desc")
            G_comp, _ = pca_channel(G, k, sort_type="desc")
            B_comp, _ = pca_channel(B, k, sort_type="desc")
            
            explained_variance_ratio = eigvals / np.sum(eigvals)
            cumvar = np.cumsum(explained_variance_ratio)
            
            final_eigvals = eigvals
            final_cumvar = cumvar
            
            # Gabungkan channel RGB dan konversi ke uint8
            compressed = np.stack((R_comp, G_comp, B_comp), axis=2)
            compressed = np.clip(compressed, 0, 255).astype(np.uint8)
            
            with cols[i]:
                st.image(compressed, caption=f"K = {k}", use_container_width=True)

        st.subheader("Analisis Grafik")
        col_grafik1, col_grafik2 = st.columns(2)
        
        with col_grafik1:
            fig1, ax1 = plt.subplots(figsize=(6, 4))
            ax1.plot(final_eigvals, marker='o', markersize=3)
            ax1.set_title("Eigenvalue (Descending)")
            ax1.grid(True)
            st.pyplot(fig1)
            
        with col_grafik2:
            fig2, ax2 = plt.subplots(figsize=(6, 4))
            ax2.plot(final_cumvar, marker='o', markersize=3)
            ax2.set_title("Cumulative Explained Variance")
            ax2.grid(True)
            st.pyplot(fig2)
            
        st.subheader("Top 10 Data (Data 10 Teratas)")
        col_data1, col_data2 = st.columns(2)
        with col_data1:
            st.write("**Top 10 Eigenvalues:**")
            st.write(final_eigvals[:10])
        with col_data2:
            st.write("**Top 10 Cumulative Variance Ratio:**")
            st.write(final_cumvar[:10])
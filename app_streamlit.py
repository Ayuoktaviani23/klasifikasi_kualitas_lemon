import streamlit as st
import pandas as pd
import joblib

model = joblib.load('model_lemon1.joblib')

st.set_page_config(
	page_title = "Klasifikasi Kualitas Lemon",
	page_icon = "🍋"
)

st.title('Klasifikasi Lemon')
st.markdown('Klasifikasi buah lemon untuk menentukan kualitas Grade A, Grade B dan Reject')


diameter = st.slider("Diameter",68.50,45.50,56.64)
berat = st.slider("Berat",145,70,105 )
tebal_kulit = st.slider("Tebal Kulit",6.00,3.40,4.32)
kadar_gula = st.slider("Kadar Gula",8.600,6.700,7.77)
asal_daerah = st.pills("Asal Daerah",['California','Malang','Medan'],default='California')
warna = st.pills("Warna",['Kuning cerah','Kuning kehijauan','Hijau pekat'], default='Kuning cerah' )
musim_panen = st.pills("Musim Panen",['Puncak','Akhir','Awal'])

if st.button("🤖Prediksi", type="primary"):
	data = pd.DataFrame([[diameter,berat,tebal_kulit,kadar_gula,asal_daerah,warna,musim_panen]], columns=["diameter","berat","tebal_kulit","kadar_gula","asal_daerah","warna","musim_panen"])
	prediksi = model.predict(data)[0]
	presentase = max(model.predict_proba(data)[0])
	st.success(f"📌Prediksi **{prediksi}** dengan tingkat keyakinan **{presentase*100:.2f}%**")
	st.balloons()

st.divider()
st.caption("Dibuat dengan :heart: oleh **Ayu Oktaviani**")


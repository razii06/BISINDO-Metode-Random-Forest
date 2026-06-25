document.addEventListener("DOMContentLoaded", () => {
    const btnMulai = document.getElementById("btn-mulai");
    const landingPage = document.getElementById("landing-page");
    const mainPage = document.getElementById("main-page");
    const videoStream = document.getElementById("video-stream");
    
    const hasilKata = document.getElementById("hasil-kata");
    const hasilAkurasi = document.getElementById("hasil-akurasi");

    let lastSpokenWord = "";

    // Ketika Tombol Mulai Diklik
    btnMulai.addEventListener("click", () => {
        // Efek transisi antar halaman
        landingPage.classList.remove("visible");
        landingPage.classList.add("hidden");
        
        setTimeout(() => {
            mainPage.classList.remove("hidden");
            mainPage.classList.add("visible");
            // Hidupkan aliran kamera
            videoStream.src = "/video_feed"; 
            
            // Mulai mengecek prediksi dari server setiap 1 detik
            setInterval(fetchPrediction, 1000);
        }, 800); // Tunggu sampai animasi fade out selesai
    });

    // Fungsi mengambil data prediksi dari Python
    async function fetchPrediction() {
        try {
            const response = await fetch('/get_prediction');
            const data = await response.json();

            // Update teks di website
            hasilKata.innerText = data.kata !== "Tidak ada deteksi" ? data.kata : "Menunggu...";
            hasilAkurasi.innerText = `Akurasi: ${data.akurasi}%`;

            // Fungsi Suara AI (Text-to-Speech)
            if (data.kata !== "Tidak ada deteksi" && data.kata !== lastSpokenWord && data.akurasi > 70) {
                speakText(data.kata);
                lastSpokenWord = data.kata; // Simpan agar tidak menyebut kata yang sama berulang-ulang
            }

        } catch (error) {
            console.error("Gagal mengambil prediksi:", error);
        }
    }

    // Fungsi Suara AI menggunakan Web Speech API
    function speakText(text) {
        if ('speechSynthesis' in window) {
            const utterance = new SpeechSynthesisUtterance(text);
            utterance.lang = 'id-ID'; // Bahasa Indonesia
            utterance.rate = 0.9;     // Kecepatan bicara (agar tidak terlalu cepat)
            window.speechSynthesis.speak(utterance);
        }
    }
});
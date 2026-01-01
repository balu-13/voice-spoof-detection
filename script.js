let mediaRecorder;
let audioChunks = [];

function startRecording() {
    const recordBtn = document.getElementById("recordBtn");
    const stopBtn = document.getElementById("stopBtn");

    navigator.mediaDevices.getUserMedia({ audio: true })
        .then(stream => {
            mediaRecorder = new MediaRecorder(stream);
            mediaRecorder.start();

            audioChunks = [];

            recordBtn.classList.add("recording");
            recordBtn.textContent = "🔴 Recording...";
            recordBtn.disabled = true;
            stopBtn.disabled = false;

            mediaRecorder.ondataavailable = e => {
                audioChunks.push(e.data);
            };

            mediaRecorder.onstop = () => {
                const audioBlob = new Blob(audioChunks, { type: "audio/wav" });
                const audioFile = new File([audioBlob], "live.wav", { type: "audio/wav" });

                const input = document.getElementById("audioFile");
                const dataTransfer = new DataTransfer();
                dataTransfer.items.add(audioFile);
                input.files = dataTransfer.files;
            };
        });
}

function stopRecording() {
    const recordBtn = document.getElementById("recordBtn");
    const stopBtn = document.getElementById("stopBtn");

    mediaRecorder.stop();

    recordBtn.classList.remove("recording");
    recordBtn.textContent = "🎤 Start Recording";
    recordBtn.disabled = false;
    stopBtn.disabled = true;
}

function showLoader() {
    document.getElementById("loader").style.display = "block";
}

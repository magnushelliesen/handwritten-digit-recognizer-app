# handwritten-digit-recognizer-app

The app is hosted on Google Cloud Run: [https://handwritten-digit-recognizer-app-569320861368.asia-east1.run.app/](https://handwritten-digit-recognizer-app-569320861368.asia-east1.run.app/).

Deploy the app to `magnushelliesen-gcp-project` by manually running the [release workflow](.github/workflows/release.yml) on `main`. It authenticates with Workload Identity Federation and uses the `pre-trained-neural-network` model bucket.

---
<p align="center">
  <img src="https://github.com/user-attachments/assets/f29b80bf-7967-44c6-95a7-09e00ecb3190" alt="Image Description" width="400"/>
</p>

---
The app uses the neural network-class: [https://github.com/magnushelliesen/neural-network](https://github.com/magnushelliesen/neural-network).

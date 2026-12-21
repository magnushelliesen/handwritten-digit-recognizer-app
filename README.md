# handwritten-digit-recognizer-app

The app is hosted on Google Cloud Run: [https://handwritten-digit-recognizer-app-569320861368.asia-east1.run.app/](https://handwritten-digit-recognizer-app-569320861368.asia-east1.run.app/).

Any changes to the app are released using a GitHub Action defined by [release.yml](https://github.com/magnushelliesen/handwritten-digit-recognizer-app/blob/main/.github/workflows/release.yml). The necessary secrets to the Google Cloud Project are stored as repo secrets.

The migrated project is deployed separately with the manually triggered [release_migrated.yml](.github/workflows/release_migrated.yml) workflow on `main`. It uses Workload Identity Federation instead of a service-account key. The migrated Cloud Run service sets `MODEL_BUCKET` to select its model bucket; without it, the app uses the original bucket.

---
<p align="center">
  <img src="https://github.com/user-attachments/assets/f29b80bf-7967-44c6-95a7-09e00ecb3190" alt="Image Description" width="400"/>
</p>

---
The app uses the neural network-class: [https://github.com/magnushelliesen/neural-network](https://github.com/magnushelliesen/neural-network).

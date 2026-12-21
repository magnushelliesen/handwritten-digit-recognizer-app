# handwritten-digit-recognizer-app

The app is hosted on [Google Cloud Run](https://handwritten-digit-recognizer-app-224115878061.asia-east1.run.app/). Any changes to the app are rolled out using a [GitHub Action](https://github.com/magnushelliesen/handwritten-digit-recognizer-app/blob/main/.github/workflows/release_migrated.yml). (The necessary service account credentials for the Google Cloud project are stored as _repo secrets_.)

Deploy the app to `magnushelliesen-gcp-project` by manually running the [release workflow](.github/workflows/release.yml) on `main`. It authenticates with Workload Identity Federation and uses the `pre-trained-neural-network` model bucket.

---
<p align="center">
  <img src="https://github.com/user-attachments/assets/f29b80bf-7967-44c6-95a7-09e00ecb3190" alt="Image Description" width="400"/>
</p>

---
The app uses the neural network-class: [https://github.com/magnushelliesen/neural-network](https://github.com/magnushelliesen/neural-network).
The app infrastructure is managed in: [https://github.com/magnushelliesen/magnushelliesen-gcp-project-terraform](https://github.com/magnushelliesen/magnushelliesen-gcp-project-terraform).

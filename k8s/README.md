# Kubernetes: evaluation and ingestion Jobs (RAGOps)

The base stack (`make cluster images apply`) is described in the top-level README. This folder adds
the two Jobs the RAGOps demo needs. Run everything from the repo root. `NS` is `rahbar`.

## 0. Images (once, and again after code changes)
```bash
make images            # api, indexer, ui (indexer image contains the verify stage)
make eval-image        # the evaluation Job image
```

## 1. Ingestion Job with verification (Part A, F)
```bash
kubectl apply -f k8s/ingest/loader-pod.yaml && kubectl wait --for=condition=Ready pod/loader -n rahbar --timeout=60s
# put the corpus on the data-lake volume (it survives pod restarts)
tar cf - -C corpus/raw . | kubectl exec -i -n rahbar loader -- tar xf - -C /data/corpus
kubectl create -f k8s/ingest/ingest-job.yaml            # first run; same corpus as the index: 0 chunks embedded
kubectl logs -n rahbar -l app=indexer --tail=20 | grep -v '"verified"'
```
A small unseen batch (some good, some with planted problems, from `corpus/batch_b/`):
```bash
for f in hostel-regulations-2026.md transport-policy-2026-truncated.md library-borrowing-policy-2026.md library-borrowing-policy-2026-copy.md; do
  kubectl cp corpus/batch_b/$f rahbar/loader:/data/corpus/$f; done
kubectl create -f k8s/ingest/ingest-job.yaml
kubectl logs -n rahbar job/$(kubectl get jobs -n rahbar -o name | grep ingest | tail -1 | cut -d/ -f2)
kubectl exec -n rahbar loader -- ls /data/data/quarantine /data/data/reports   # quarantine and reports live on the volume
```

## 2. Evaluation Job and release gate (Part B, C, F)
```bash
kubectl apply -f k8s/eval/eval-config.yaml -f k8s/eval/eval-netpol.yaml
kubectl port-forward -n rahbar svc/api 8010:8000 &      # not needed by the Job; handy for curl
# baseline: first run on a fresh results volume becomes /results/baseline.json
sed 's/value: candidate/value: baseline/' k8s/eval/eval-job.yaml | kubectl create -f -
kubectl get jobs -n rahbar -w                           # Complete = gate passed (exit 0)
```
A candidate that must be blocked (retrieve only 2 chunks), then restored:
```bash
kubectl patch configmap rahbar-config -n rahbar --type merge -p '{"data":{"TOP_K":"2"}}'
kubectl rollout restart deploy/api -n rahbar && kubectl rollout status deploy/api -n rahbar
kubectl create -f k8s/eval/eval-job.yaml                # exits 1: Failed Job = release blocked
kubectl logs -n rahbar job/$(kubectl get jobs -n rahbar -o name | grep eval | tail -1 | cut -d/ -f2)
kubectl patch configmap rahbar-config -n rahbar --type merge -p '{"data":{"TOP_K":"5"}}'
kubectl rollout restart deploy/api -n rahbar && kubectl rollout status deploy/api -n rahbar
kubectl create -f k8s/eval/eval-job.yaml                # exits 0: release allowed
```
Change a threshold without rebuilding anything: edit the ConfigMap, run the Job again.
```bash
kubectl edit configmap gate-config -n rahbar            # for example recall5-drop value 0.02 -> 0.9
```
Result files are on the `eval-results` volume: `kubectl run -n rahbar peek --rm -it --restart=Never --image=busybox:1.36 --overrides='{"spec":{"containers":[{"name":"peek","image":"busybox:1.36","command":["ls","/results"],"volumeMounts":[{"name":"r","mountPath":"/results"}]}],"volumes":[{"name":"r","persistentVolumeClaim":{"claimName":"eval-results"}}]}}'`

The in-cluster Job runs the retrieval levels only (`--levels component`): an answer takes 1 to 2 minutes
on CPU, so the end-to-end level is run from a laptop (`make suite`). The end-to-end gate rules are
`optional` in the ConfigMap for that reason.

## Not done
Candidate Deployment with its own collection, `maxUnavailable: 0` rolling update demo, `rollout undo`
with a trace showing the previous collection, traces on a volume, and a ConfigMap for the verify thresholds.

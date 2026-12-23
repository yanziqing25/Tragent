# Build the Vue app, then serve it from Nginx, which also fronts the API and the object store.
FROM node:slim AS build
WORKDIR /app
COPY package.json package-lock.json ./
RUN npm ci
COPY . .
# Leave empty to call the API on the app's own origin, as behind this image's Nginx.
ARG VITE_API_BASE_URL=""
RUN npm run build

FROM nginx:alpine
# The image writes the template's upstreams into its config when it starts.
COPY nginx.conf.template /etc/nginx/templates/default.conf.template
ENV API_UPSTREAM=api:8000 STORE_UPSTREAM=seaweedfs:8333
COPY --from=build /app/dist /usr/share/nginx/html

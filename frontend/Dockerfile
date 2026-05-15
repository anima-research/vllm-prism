FROM node:22-alpine
WORKDIR /app
COPY package.json server.js index.html experiments.html ./
COPY vendor/ ./vendor/
EXPOSE 3000
CMD ["node", "server.js"]
